"""Pure MLX port of Direct3D-V3 SparseDiT, SparseAttention, and PixelAttentionDecoder."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from ..kernels.metal_attention import VarlenWindowPlan, sdpa_fused_d128, varlen_self_attention_fused, varlen_self_attention_ref


class FP32LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = mx.ones((dim,))
            self.bias = mx.zeros((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight.astype(mx.float32) if self.affine else None
        b = self.bias.astype(mx.float32) if self.affine else None
        return mx.fast.layer_norm(x.astype(mx.float32), w, b, self.eps).astype(x.dtype)


class FP32RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight.astype(mx.float32) if self.affine else None
        return mx.fast.rms_norm(x.astype(mx.float32), w, self.eps).astype(x.dtype)


class MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_size: int, max_period: float = 10000.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_period = max_period
        self.mlp0 = nn.Linear(hidden_size, freq_size, bias=True)
        self.mlp2 = nn.Linear(freq_size, hidden_size, bias=True)

    def _sinusoidal(self, timesteps: mx.array) -> mx.array:
        half = self.hidden_size // 2
        exponent = -math.log(self.max_period) * mx.arange(0, half, dtype=mx.float32) / half
        emb = mx.exp(exponent)
        emb = timesteps.astype(mx.float32)[:, None] * emb[None, :]
        out = mx.concatenate([mx.sin(emb), mx.cos(emb)], axis=-1)
        if self.hidden_size % 2 == 1:
            out = mx.pad(out, [(0, 0), (0, 1)])
        return out

    def __call__(self, t: mx.array) -> mx.array:
        t_freq = self._sinusoidal(t).astype(self.mlp0.weight.dtype)
        return self.mlp2(nn.gelu(self.mlp0(t_freq)))[:, None, :]


class WindowPartition:
    """Precomputed sparse 3D shifted-window sort indices and Metal block schedule."""

    def __init__(self, coords_np: np.ndarray, window_size: int, shift_window: int = 0, q_per_tg: int = 4):
        shifted = coords_np.astype(np.int64, copy=True)
        shifted[:, 1:] += int(shift_window)
        max_coords = shifted[:, 1:].max(axis=0)
        num_windows = [math.ceil((int(mc) + 1) / window_size) for mc in max_coords]
        offset = np.cumprod([1] + num_windows[::-1])[::-1]
        shifted[:, 1:] //= int(window_size)
        shifted_idx = (shifted * offset[None, :]).sum(axis=1)
        fwd = np.argsort(shifted_idx, kind="stable").astype(np.int32)
        bwd = np.empty_like(fwd)
        bwd[fwd] = np.arange(len(fwd), dtype=np.int32)
        counts = np.bincount(shifted_idx)
        seq_lens = counts[counts != 0].tolist()

        self.fwd_indices = mx.array(fwd, dtype=mx.int32)
        self.bwd_indices = mx.array(bwd, dtype=mx.int32)
        self.seq_lens = seq_lens
        self.plan = VarlenWindowPlan(seq_lens)


class SparseRotaryPositionEmbedder:
    """Exact 3D rotary position embedder matching PyTorch view_as_complex."""

    def __init__(self, head_dim: int, dim: int = 3, rope_freq: tuple[float, float] = (1.0, 10000.0)):
        self.head_dim = head_dim
        self.dim = dim
        self.freq_dim = head_dim // 2 // dim
        freqs = np.arange(self.freq_dim, dtype=np.float32) / self.freq_dim
        self.freqs = rope_freq[0] / (rope_freq[1] ** freqs)

    def get_cos_sin(self, xyz_np: np.ndarray) -> tuple[mx.array, mx.array]:
        # xyz_np: (N, 3) int32
        phases = np.outer(xyz_np.reshape(-1).astype(np.float32), self.freqs)
        phases = phases.reshape(xyz_np.shape[0], self.dim * self.freq_dim)
        half = self.head_dim // 2
        if phases.shape[-1] < half:
            pad = np.zeros((phases.shape[0], half - phases.shape[-1]), dtype=np.float32)
            phases = np.concatenate([phases, pad], axis=-1)
        return mx.array(np.cos(phases), dtype=mx.float32), mx.array(np.sin(phases), dtype=mx.float32)

    @staticmethod
    def apply(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        # x: (N, H, D), cos/sin: (N, D/2)
        orig_dtype = x.dtype
        xf = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
        xr, xi = xf[..., 0], xf[..., 1]
        c = cos[:, None, :]
        s = sin[:, None, :]
        yr = xr * c - xi * s
        yi = xr * s + xi * c
        return mx.stack([yr, yi], axis=-1).reshape(x.shape).astype(orig_dtype)


class Attention(nn.Module):
    """Split-window self-attention: half heads unshifted, half heads shifted."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = False, qk_norm: bool = True, use_metal: bool = True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_metal = use_metal
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.q_norm = FP32RMSNorm(self.head_dim, affine=True) if qk_norm else None
        self.k_norm = FP32RMSNorm(self.head_dim, affine=True) if qk_norm else None
        self.out_proj = nn.Linear(dim, dim, bias=True)

    def _window_attn(self, q: mx.array, k: mx.array, v: mx.array, part: WindowPartition) -> mx.array:
        qf = q[part.fwd_indices]
        kf = k[part.fwd_indices]
        vf = v[part.fwd_indices]
        if self.use_metal:
            out = varlen_self_attention_fused(qf, kf, vf, part.plan)
        else:
            out = varlen_self_attention_ref(qf, kf, vf, part.seq_lens)
        return out[part.bwd_indices]

    def __call__(
        self,
        x: mx.array,
        rope_cos_sin: tuple[mx.array, mx.array],
        window_cache: tuple[WindowPartition, WindowPartition],
    ) -> mx.array:
        n = x.shape[0]
        q = self.to_q(x).reshape(n, self.num_heads, self.head_dim)
        k = self.to_k(x).reshape(n, self.num_heads, self.head_dim)
        v = self.to_v(x).reshape(n, self.num_heads, self.head_dim)
        cos, sin = rope_cos_sin
        q = SparseRotaryPositionEmbedder.apply(q, cos, sin)
        k = SparseRotaryPositionEmbedder.apply(k, cos, sin)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        hh = self.num_heads // 2
        part0, part1 = window_cache
        x0 = self._window_attn(q[:, :hh, :], k[:, :hh, :], v[:, :hh, :], part0)
        x1 = self._window_attn(q[:, hh:, :], k[:, hh:, :], v[:, hh:, :], part1)
        out = mx.concatenate([x0, x1], axis=1).reshape(n, self.dim)
        return self.out_proj(out)


class CrossAttention(nn.Module):
    def __init__(self, qdim: int, kdim: int, num_heads: int, qkv_bias: bool = False, qk_norm: bool = True):
        super().__init__()
        self.qdim = qdim
        self.num_heads = num_heads
        self.head_dim = qdim // num_heads
        self.scale = self.head_dim ** -0.5
        self.to_q = nn.Linear(qdim, qdim, bias=qkv_bias)
        self.to_k = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.to_v = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.q_norm = FP32RMSNorm(self.head_dim, affine=True) if qk_norm else None
        self.k_norm = FP32RMSNorm(self.head_dim, affine=True) if qk_norm else None
        self.out_proj = nn.Linear(qdim, qdim, bias=True)

    def __call__(self, x: mx.array, y: mx.array) -> mx.array:
        # Inference uses single item batch: x (N, qdim), y (1, S, kdim)
        n = x.shape[0]
        s = y.shape[1]
        q = self.to_q(x).reshape(n, self.num_heads, self.head_dim)
        k = self.to_k(y).reshape(s, self.num_heads, self.head_dim)
        v = self.to_v(y).reshape(s, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        # Chunk Q to avoid large intermediate buffers at N=180k on memory-constrained Macs.
        chunk = 16384
        kt = k.transpose(1, 0, 2)[None]  # (1, H, S, D)
        vt = v.transpose(1, 0, 2)[None]
        if n <= chunk:
            qt = q.transpose(1, 0, 2)[None]
            ctx = sdpa_fused_d128(qt, kt, vt, orig_d=self.head_dim)
            ctx = ctx[0].transpose(1, 0, 2).reshape(n, self.qdim)
        else:
            parts = []
            for st in range(0, n, chunk):
                qt = q[st : st + chunk].transpose(1, 0, 2)[None]
                cp = sdpa_fused_d128(qt, kt, vt, orig_d=self.head_dim)
                parts.append(cp[0].transpose(1, 0, 2).reshape(qt.shape[2], self.qdim))
            ctx = mx.concatenate(parts, axis=0)
        return self.out_proj(ctx)


class SparseDiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        context_dim: int,
        qk_norm: bool,
        qkv_bias: bool,
        skip_connection: bool,
        use_metal: bool = True,
    ):
        super().__init__()
        self.norm1 = FP32LayerNorm(hidden_size, affine=True)
        self.attn1 = Attention(hidden_size, num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, use_metal=use_metal)
        self.norm2 = FP32LayerNorm(hidden_size, affine=True)
        self.attn2 = CrossAttention(hidden_size, context_dim, num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.norm3 = FP32LayerNorm(hidden_size, affine=True)
        self.has_skip = skip_connection
        if skip_connection:
            self.skip_norm = FP32LayerNorm(hidden_size, affine=True)
            self.skip_linear = nn.Linear(2 * hidden_size, hidden_size)
        self.mlp = MLP(hidden_size)
        self.adaLN_linear = nn.Linear(hidden_size, 6 * hidden_size, bias=True)

    def __call__(
        self,
        x: mx.array,
        c: mx.array,
        cond: mx.array,
        rope_cos_sin: tuple[mx.array, mx.array],
        window_cache: tuple[WindowPartition, WindowPartition],
        skip_value: mx.array | None = None,
    ) -> mx.array:
        if self.has_skip and skip_value is not None:
            x = self.skip_norm(self.skip_linear(mx.concatenate([skip_value, x], axis=-1)))
        mod = self.adaLN_linear(nn.silu(c)).squeeze(1)  # (1, 6*H)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(mod, 6, axis=-1)
        x_norm = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        x = x + self.attn1(x_norm, rope_cos_sin, window_cache) * gate_msa
        x = x + self.attn2(self.norm2(x), cond)
        mlp_in = self.norm3(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + self.mlp(mlp_in) * gate_mlp
        return x


class DecoderFinalLayer(nn.Module):
    def __init__(self, model_channels: int, out_channels: int, affine: bool = False):
        super().__init__()
        self.norm_final = FP32LayerNorm(model_channels, affine=affine)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(self.norm_final(x))


class PixelAttentionBlock(nn.Module):
    def __init__(self, channels: int, z_channels: int, patch_size: int, num_heads: int, qkv_bias: bool, qk_norm: bool, use_metal: bool = True):
        super().__init__()
        self.channels = channels
        self.patch_size = patch_size
        p3 = patch_size**3
        self.norm1 = FP32LayerNorm(channels, affine=True)
        self.compact_proj = nn.Linear(p3 * channels, z_channels)
        self.compact_unproj = nn.Linear(z_channels, p3 * channels)
        self.attn1 = Attention(z_channels, num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm, use_metal=use_metal)
        self.norm2 = FP32LayerNorm(channels, affine=True)
        self.mlp = MLP(channels)
        self.adaLN_linear = nn.Linear(z_channels, p3 * 6 * channels, bias=True)

    def __call__(
        self,
        x: mx.array,
        y: mx.array,
        rope_cos_sin: tuple[mx.array, mx.array],
        window_cache: tuple[WindowPartition, WindowPartition],
        chunk_size: int = 1024,
    ) -> mx.array:
        n = x.shape[0]
        p3 = self.patch_size**3
        compact_parts = []
        for st in range(0, n, chunk_size):
            en = min(n, st + chunk_size)
            ss = self.adaLN_linear(nn.silu(y[st:en])).reshape(-1, p3, 6, self.channels)
            shift, scale = ss[:, :, 0], ss[:, :, 1]
            normed = (1.0 + scale) * self.norm1(x[st:en]) + shift
            compact_parts.append(self.compact_proj(normed.reshape(-1, p3 * self.channels)))
        compact = mx.concatenate(compact_parts, axis=0)
        attended = self.attn1(compact, rope_cos_sin, window_cache)
        del compact, compact_parts
        out_parts = []
        for st in range(0, n, chunk_size):
            en = min(n, st + chunk_size)
            mod = self.adaLN_linear(nn.silu(y[st:en])).reshape(-1, p3, 6, self.channels)
            gate, shift, scale, mlp_gate = mod[:, :, 2], mod[:, :, 3], mod[:, :, 4], mod[:, :, 5]
            unp = self.compact_unproj(attended[st:en]).reshape(-1, p3, self.channels)
            res = x[st:en] + gate * unp
            out_parts.append(res + mlp_gate * self.mlp((1.0 + scale) * self.norm2(res) + shift))
        return mx.concatenate(out_parts, axis=0)


class PixelAttentionDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        z_channels: int,
        num_res_blocks: int,
        patch_size: int,
        num_heads: int,
        qkv_bias: bool,
        qk_norm: bool,
        use_metal: bool = True,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = [
            PixelAttentionBlock(model_channels, z_channels, patch_size, num_heads, qkv_bias, qk_norm, use_metal=use_metal)
            for _ in range(num_res_blocks)
        ]
        self.final_layer = DecoderFinalLayer(model_channels, out_channels, affine=False)

    def __call__(
        self,
        x: mx.array,
        c: mx.array,
        rope_cos_sin: tuple[mx.array, mx.array],
        window_cache: tuple[WindowPartition, WindowPartition],
    ) -> mx.array:
        x = self.input_proj(x)
        for blk in self.res_blocks:
            x = blk(x, c, rope_cos_sin, window_cache)
        return self.final_layer(x)


def _remap_key(k: str) -> str:
    k = k.replace(".adaLN_modulation.1.", ".adaLN_linear.")
    k = k.replace("t_embedder.mlp.0.", "t_embedder.mlp0.")
    k = k.replace("t_embedder.mlp.2.", "t_embedder.mlp2.")
    return k


class SparseDiTMLX(nn.Module):
    def __init__(self, cfg: dict, use_metal: bool = True):
        super().__init__()
        self.cfg = cfg
        self.depth = cfg["depth"]
        self.in_channels = cfg["in_channels"]
        self.out_channels = cfg["in_channels"]
        self.hidden_size = cfg["hidden_size"]
        self.num_heads = cfg["num_heads"]
        self.patch_size = cfg["patch_size"]
        self.window_size = cfg["window_size"]
        self.shift_window = cfg["shift_window"]
        self.time_factor = cfg["time_factor"]
        self.rope = SparseRotaryPositionEmbedder(self.hidden_size // self.num_heads, dim=3)
        self.x_embedder = nn.Linear(self.in_channels * self.patch_size**3, self.hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(self.hidden_size, self.hidden_size * 4)
        self.blocks = [
            SparseDiTBlock(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                context_dim=cfg["context_dim"],
                qk_norm=cfg["qk_norm"],
                qkv_bias=cfg["qkv_bias"],
                skip_connection=layer > self.depth // 2,
                use_metal=use_metal,
            )
            for layer in range(self.depth)
        ]
        self.decoder = PixelAttentionDecoder(
            in_channels=self.in_channels,
            model_channels=cfg["decoder_hidden_size"],
            out_channels=self.in_channels,
            z_channels=self.hidden_size,
            num_res_blocks=cfg["num_decoder_blocks"],
            patch_size=self.patch_size,
            num_heads=self.num_heads,
            qkv_bias=cfg["qkv_bias"],
            qk_norm=cfg["qk_norm"],
            use_metal=use_metal,
        )

    @classmethod
    def from_safetensors(cls, path: str | Path, cfg: dict, *, dtype: mx.Dtype = mx.bfloat16, use_metal: bool = True) -> "SparseDiTMLX":
        model = cls(cfg, use_metal=use_metal)
        weights: list[tuple[str, mx.array]] = []
        with safe_open(str(path), framework="np", device="cpu") as f:
            raw_keys = sorted(f.keys())
            for k in raw_keys:
                mk = _remap_key(k)
                weights.append((mk, mx.array(f.get_tensor(k)).astype(dtype)))
        # Validate no missing parameters (strict load check).
        model.load_weights(weights, strict=True)
        mx.eval(model.parameters())
        model.eval()
        return model

    def prepare_geometry_cache(self, coords_np: np.ndarray) -> tuple[tuple[mx.array, mx.array], tuple[WindowPartition, WindowPartition]]:
        rope_cos_sin = self.rope.get_cos_sin(coords_np[:, 1:])
        w0 = WindowPartition(coords_np, self.window_size, 0)
        w1 = WindowPartition(coords_np, self.window_size, self.shift_window)
        return rope_cos_sin, (w0, w1)

    def __call__(
        self,
        x: mx.array,
        t: mx.array,
        cond: mx.array,
        rope_cos_sin: tuple[mx.array, mx.array],
        window_cache: tuple[WindowPartition, WindowPartition],
    ) -> mx.array:
        x = x.astype(cond.dtype)
        t = t.astype(cond.dtype)
        c = self.t_embedder(t * self.time_factor)
        s = self.x_embedder(x)
        skips: list[mx.array] = []
        mid = self.depth // 2
        for layer, blk in enumerate(self.blocks):
            skip_val = None if layer <= mid else skips.pop()
            s = blk(s, c, cond, rope_cos_sin, window_cache, skip_value=skip_val)
            if layer < mid:
                skips.append(s)
        xp = x.reshape(-1, self.patch_size**3, self.in_channels)
        out = self.decoder(xp, s, rope_cos_sin, window_cache)
        if self.out_channels == 1:
            out = out.squeeze(-1)
        return mx.clip(out, -1.0, 1.0)
