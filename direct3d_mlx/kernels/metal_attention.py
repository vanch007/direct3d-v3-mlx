"""High-speed fused varlen self-attention for Direct3D-V3 SparseDiT on Apple Silicon MLX.

Key discovery on MLX 0.31.0:
  - head_dim=96 falls back to unfused O(L^2) attention (17.4 GB at L=32768).
  - Zero-padding Q, K, V from D=96 -> D=128 with explicit scale=1/sqrt(96) and slicing
    output back to :96 hits MLX's fused FlashAttention (steel_attention) kernel:
    28.8x less peak memory (0.60 GB vs 17.4 GB at L=32768) and 1.45-1.84x faster.
  - Small windows are grouped into length buckets for batched SDPA; large windows
    run unpadded exact fused SDPA (zero padding waste).
  - Retains the custom Metal varlen kernel as an optional standalone reference/fallback.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np

_BUCKET_EDGES = (32, 64, 128, 256, 512)


def _pad_head_dim(x: mx.array, target_d: int = 128) -> mx.array:
    d = x.shape[-1]
    if d >= target_d:
        return x
    pad_w = [(0, 0)] * (x.ndim - 1) + [(0, target_d - d)]
    return mx.pad(x, pad_w)


def sdpa_fused_d128(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    mask: mx.array | None = None,
    orig_d: int | None = None,
) -> mx.array:
    """Fused MLX FlashAttention via D->128 zero-padding (exact math, O(L) memory)."""
    d = orig_d if orig_d is not None else q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    if q.shape[-1] in (64, 128):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    if q.shape[-1] < 128:
        qp = _pad_head_dim(q, 128)
        kp = _pad_head_dim(k, 128)
        vp = _pad_head_dim(v, 128)
        out = mx.fast.scaled_dot_product_attention(qp, kp, vp, scale=scale, mask=mask)
        return out[..., :d]
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


class VarlenWindowPlan:
    """Precomputed bucketing plan mapping sorted varlen windows to batched/direct SDPA."""

    def __init__(self, seq_lens: list[int]):
        self.seq_lens = seq_lens
        self.total_tokens = sum(seq_lens)
        # (offset, length) per window
        spans = []
        off = 0
        for sl in seq_lens:
            spans.append((off, sl))
            off += sl

        self.buckets: list[tuple[int, np.ndarray, np.ndarray, mx.array, np.ndarray]] = []
        # Group windows <= max(_BUCKET_EDGES) into padded buckets.
        grouped: dict[int, list[tuple[int, int]]] = {}
        self.large_spans: list[tuple[int, int]] = []
        for s_off, sl in spans:
            if sl <= _BUCKET_EDGES[-1]:
                cap = next(b for b in _BUCKET_EDGES if sl <= b)
                grouped.setdefault(cap, []).append((s_off, sl))
            else:
                self.large_spans.append((s_off, sl))

        # Reorder indices so gather/scatter stays purely vectorized on GPU.
        scatter_order = []
        for cap in sorted(grouped.keys()):
            items = grouped[cap]
            b_cnt = len(items)
            # Build flat gather index (b_cnt, cap) clamping pad slots to window start.
            gather = np.zeros((b_cnt, cap), dtype=np.int32)
            # Bool mask: True = attend, False = masked out.
            mask_np = np.zeros((b_cnt, 1, 1, cap), dtype=bool)
            src_pos = np.empty(sum(sl for _, sl in items), dtype=np.int32)
            valid_flat = np.empty(sum(sl for _, sl in items), dtype=np.int32)
            cur = 0
            for bi, (s_off, sl) in enumerate(items):
                gather[bi, :sl] = np.arange(s_off, s_off + sl, dtype=np.int32)
                gather[bi, sl:] = s_off
                mask_np[bi, 0, 0, :sl] = True
                src_pos[cur : cur + sl] = np.arange(s_off, s_off + sl, dtype=np.int32)
                valid_flat[cur : cur + sl] = np.arange(bi * cap, bi * cap + sl, dtype=np.int32)
                cur += sl
            self.buckets.append((cap, gather, valid_flat, mx.array(mask_np), src_pos))
            scatter_order.append(src_pos)

        for s_off, sl in self.large_spans:
            scatter_order.append(np.arange(s_off, s_off + sl, dtype=np.int32))

        if scatter_order:
            combined = np.concatenate(scatter_order)
            inv = np.empty_like(combined)
            inv[combined] = np.arange(len(combined), dtype=np.int32)
            self.inv_order = mx.array(inv, dtype=mx.int32)
        else:
            self.inv_order = mx.array([], dtype=mx.int32)

        # Pre-upload gather/valid_flat arrays to MLX.
        self._gpu_buckets = [
            (cap, mx.array(gather.reshape(-1), dtype=mx.int32), len(gather), mx.array(valid_flat, dtype=mx.int32), mask_mx)
            for cap, gather, valid_flat, mask_mx, _ in self.buckets
        ]


def varlen_self_attention_fused(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    plan: VarlenWindowPlan,
) -> mx.array:
    """Fast bucketed + fused D=128 FlashAttention for sparse shifted windows.

    q, k, v: contiguous (M, H, D).
    """
    m, h, d = q.shape
    if m == 0:
        return q
    # Pad D once for all windows so both bucketed and large calls hit fused FlashAttention.
    pad_d = 128 if 64 < d < 128 else d
    scale = 1.0 / math.sqrt(d)
    qp = _pad_head_dim(q, pad_d) if pad_d != d else q
    kp = _pad_head_dim(k, pad_d) if pad_d != d else k
    vp = _pad_head_dim(v, pad_d) if pad_d != d else v

    outputs: list[mx.array] = []
    # Small/medium windows: batched masked SDPA per bucket.
    for cap, g_idx, b_cnt, valid_flat, mask_mx in plan._gpu_buckets:
        qb = qp[g_idx].reshape(b_cnt, cap, h, pad_d).transpose(0, 2, 1, 3)
        kb = kp[g_idx].reshape(b_cnt, cap, h, pad_d).transpose(0, 2, 1, 3)
        vb = vp[g_idx].reshape(b_cnt, cap, h, pad_d).transpose(0, 2, 1, 3)
        ob = mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=scale, mask=mask_mx)
        ob = ob.transpose(0, 2, 1, 3).reshape(b_cnt * cap, h, pad_d)
        outputs.append(ob[valid_flat, :, :d])

    # Large windows: unpadded exact fused FlashAttention (O(L) memory with D=128).
    for s_off, sl in plan.large_spans:
        end = s_off + sl
        ql = qp[s_off:end].transpose(1, 0, 2)[None]
        kl = kp[s_off:end].transpose(1, 0, 2)[None]
        vl = vp[s_off:end].transpose(1, 0, 2)[None]
        ol = mx.fast.scaled_dot_product_attention(ql, kl, vl, scale=scale)
        outputs.append(ol[0].transpose(1, 0, 2)[:, :, :d])

    cat = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=0)
    return cat[plan.inv_order]


# --- Optional custom Metal online-softmax kernel (retained for parity verification) ---

_VARLEN_ATTN_SRC = r"""
    constexpr uint Q_PER_TG = 4;
    constexpr uint K_TILE = 32;
    constexpr uint SIMD_SIZE = 32;

    uint tid_tg = thread_position_in_threadgroup.x;
    uint sg = tid_tg / SIMD_SIZE;
    uint lane = tid_tg & (SIMD_SIZE - 1);
    uint block_idx = threadgroup_position_in_grid.x;
    uint h = threadgroup_position_in_grid.y;

    int w_start = blocks[block_idx * 3 + 0];
    int w_end   = blocks[block_idx * 3 + 1];
    int q_base  = blocks[block_idx * 3 + 2];
    int q_idx   = q_base + int(sg);
    bool valid_q = (q_idx < w_end);

    uint H = uint(meta[0]);
    uint D = uint(meta[1]);
    float scale = 1.0f / sqrt(float(D));

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_vec = (D + SIMD_SIZE - 1) / SIMD_SIZE;

    if (valid_q) {
        size_t q_off = (size_t(q_idx) * H + h) * D;
        for (uint v = 0; v < n_vec; ++v) {
            uint d = lane + v * SIMD_SIZE;
            if (d < D) q_reg[v] = float(q[q_off + d]);
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    threadgroup T k_s[K_TILE * 128];
    threadgroup T v_s[K_TILE * 128];

    uint total_tg = Q_PER_TG * SIMD_SIZE;
    for (int k_base = w_start; k_base < w_end; k_base += int(K_TILE)) {
        int tile_len = min(int(K_TILE), w_end - k_base);
        uint num_elems = uint(tile_len) * D;
        for (uint idx = tid_tg; idx < num_elems; idx += total_tg) {
            uint r = idx / D;
            uint c = idx - r * D;
            size_t kv_off = (size_t(k_base + int(r)) * H + h) * D + c;
            k_s[r * D + c] = k[kv_off];
            v_s[r * D + c] = v[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_q) {
            for (int r = 0; r < tile_len; ++r) {
                float dot = 0.0f;
                size_t row = size_t(r) * D;
                for (uint vv = 0; vv < n_vec; ++vv) {
                    uint d = lane + vv * SIMD_SIZE;
                    if (d < D) dot += q_reg[vv] * float(k_s[row + d]);
                }
                dot = simd_sum(dot) * scale;
                float m_new = max(m_i, dot);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
                float p = exp(dot - m_new);
                l_i = l_i * alpha + p;
                for (uint vv = 0; vv < n_vec; ++vv) {
                    uint d = lane + vv * SIMD_SIZE;
                    if (d < D) o_reg[vv] = o_reg[vv] * alpha + p * float(v_s[row + d]);
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q && l_i > 0.0f) {
        float inv_l = 1.0f / l_i;
        size_t o_off = (size_t(q_idx) * H + h) * D;
        for (uint vv = 0; vv < n_vec; ++vv) {
            uint d = lane + vv * SIMD_SIZE;
            if (d < D) out[o_off + d] = T(o_reg[vv] * inv_l);
        }
    }
"""


@lru_cache(maxsize=4)
def _get_varlen_kernel():
    return mx.fast.metal_kernel(
        name="sparse_varlen_attn_v1",
        input_names=["q", "k", "v", "blocks", "meta"],
        output_names=["out"],
        source=_VARLEN_ATTN_SRC,
    )


def build_window_blocks(seq_lens: list[int], q_per_tg: int = 4) -> np.ndarray:
    blocks = []
    offset = 0
    for sl in seq_lens:
        end = offset + sl
        q_base = offset
        while q_base < end:
            blocks.append((offset, end, q_base))
            q_base += q_per_tg
        offset = end
    return np.asarray(blocks, dtype=np.int32)


def varlen_self_attention_metal(q: mx.array, k: mx.array, v: mx.array, blocks: mx.array) -> mx.array:
    m, h, d = q.shape
    orig_dtype = q.dtype
    compute_dtype = mx.float16 if orig_dtype == mx.float32 else orig_dtype
    q_in = q.astype(compute_dtype) if orig_dtype != compute_dtype else q
    k_in = k.astype(compute_dtype) if orig_dtype != compute_dtype else k
    v_in = v.astype(compute_dtype) if orig_dtype != compute_dtype else v
    meta = mx.array([h, d], dtype=mx.int32)
    out = _get_varlen_kernel()(
        inputs=[q_in, k_in, v_in, blocks, meta],
        template=[("T", compute_dtype)],
        grid=(blocks.shape[0] * 128, h, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, h, d)],
        output_dtypes=[compute_dtype],
    )[0]
    return out.astype(orig_dtype) if orig_dtype != compute_dtype else out


def varlen_self_attention_ref(q: mx.array, k: mx.array, v: mx.array, seq_lens: list[int]) -> mx.array:
    _, h, d = q.shape
    scale = 1.0 / math.sqrt(d)
    parts = []
    off = 0
    for sl in seq_lens:
        end = off + sl
        qw = q[off:end].transpose(1, 0, 2)[None]
        kw = k[off:end].transpose(1, 0, 2)[None]
        vw = v[off:end].transpose(1, 0, 2)[None]
        ow = mx.fast.scaled_dot_product_attention(qw, kw, vw, scale=scale)
        parts.append(ow[0].transpose(1, 0, 2))
        off = end
    return mx.concatenate(parts, axis=0)
