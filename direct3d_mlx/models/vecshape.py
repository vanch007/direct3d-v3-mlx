"""Pure MLX port of VecShape (VecSetDiT + ShapeVAEDecoder + GeoDecoder + SurfaceGrid)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open
from scipy.ndimage import maximum_filter
from skimage.measure import marching_cubes


def _fp32_ln(x: mx.array, w: mx.array, b: mx.array, eps: float) -> mx.array:
    return mx.fast.layer_norm(x.astype(mx.float32), w.astype(mx.float32), b.astype(mx.float32), eps).astype(x.dtype)


class VecMLP(nn.Module):
    def __init__(self, width: int, ratio: int = 4):
        super().__init__()
        hidden = int(width * ratio)
        self.fc0 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc0(x)))


class VecTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_size: int, max_period: float = 10000.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_period = max_period
        self.mlp0 = nn.Linear(hidden_size, freq_size, bias=True)
        self.mlp2 = nn.Linear(freq_size, hidden_size, bias=True)

    def __call__(self, t: mx.array) -> mx.array:
        half = self.hidden_size // 2
        exp = -math.log(self.max_period) * mx.arange(0, half, dtype=mx.float32) / half
        emb = t.astype(mx.float32)[:, None] * mx.exp(exp)[None, :]
        freq = mx.concatenate([mx.sin(emb), mx.cos(emb)], axis=-1).astype(self.mlp0.weight.dtype)
        return self.mlp2(nn.gelu(self.mlp0(freq)))[:, None, :]


class VecAttention(nn.Module):
    def __init__(self, width: int, heads: int, context_width: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.channels = width // heads
        self.scale = self.channels ** -0.5
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(context_width, width, bias=False)
        self.value = nn.Linear(context_width, width, bias=False)
        self.query_norm = nn.RMSNorm(self.channels, eps=eps)
        self.key_norm = nn.RMSNorm(self.channels, eps=eps)
        self.output = nn.Linear(width, width)

    def _unpack(self, *projs: mx.array) -> list[mx.array]:
        # Matches upstream VecSetDiT.Attention.unpack interleaved head layout.
        packed = mx.concatenate(projs, axis=-1)
        b, n, _ = packed.shape
        packed = packed.reshape(b, n, self.heads, -1)
        return mx.split(packed, len(projs), axis=-1)

    def __call__(self, x: mx.array, c: mx.array | None = None) -> mx.array:
        q = self.query(x)
        if c is None:
            q, k, v = self._unpack(q, self.key(x), self.value(x))
        else:
            b, n, _ = q.shape
            q = q.reshape(b, n, self.heads, self.channels)
            k, v = self._unpack(self.key(c), self.value(c))
        q = self.query_norm(q).astype(v.dtype).transpose(0, 2, 1, 3)
        k = self.key_norm(k).astype(v.dtype).transpose(0, 2, 1, 3)
        vt = v.transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, vt, scale=self.scale)
        return self.output(out.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], -1))


class VecSetDiTBlock(nn.Module):
    def __init__(self, width: int, heads: int, context_width: int, ratio: int, eps: float, skip_connection: bool):
        super().__init__()
        self.has_skip = skip_connection
        if skip_connection:
            self.skip_linear = nn.Linear(width * 2, width)
            self.skip_norm = nn.LayerNorm(width, eps=eps)
        self.norm0 = nn.LayerNorm(width, eps=eps)
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.norm2 = nn.LayerNorm(width, eps=eps)
        self.self_attn = VecAttention(width, heads, width, eps)
        self.cross_attn = VecAttention(width, heads, context_width, eps)
        self.ff = VecMLP(width, ratio)

    def __call__(self, x: mx.array, c: mx.array, skip_value: mx.array | None = None) -> mx.array:
        if self.has_skip and skip_value is not None:
            x = self.skip_norm(self.skip_linear(mx.concatenate([skip_value, x], axis=-1)))
        x = x + self.self_attn(self.norm0(x))
        x = x + self.cross_attn(self.norm1(x), c)
        return x + self.ff(self.norm2(x))


class VecSetDiTMLX(nn.Module):
    def __init__(self, cfg: dict, norm_eps: float = 1e-6):
        super().__init__()
        self.latent_dim = cfg["latent_dim"]
        width = cfg["width"]
        heads = cfg["heads"]
        depth = cfg["depth"]
        ratio = cfg["mlp_ratio"]
        ctx = cfg["context_width"]
        self.midpoint = depth // 2
        self.x_embedder = nn.Linear(self.latent_dim, width)
        self.t_embedder = VecTimestepEmbedder(width, int(width * ratio))
        self.layers = [
            VecSetDiTBlock(width, heads, ctx, ratio, norm_eps, skip_connection=i > self.midpoint)
            for i in range(depth)
        ]
        self.output_norm = nn.LayerNorm(width, eps=norm_eps)
        self.out_proj = nn.Linear(width, self.latent_dim)

    @classmethod
    def from_safetensors(cls, path: str | Path, cfg: dict, *, dtype: mx.Dtype = mx.float16) -> "VecSetDiTMLX":
        model = cls(cfg)
        weights = []
        with safe_open(str(path), framework="np", device="cpu") as f:
            for k in sorted(f.keys()):
                mk = (
                    k.replace(".ff.0.", ".ff.fc0.")
                    .replace(".ff.2.", ".ff.fc2.")
                    .replace("t_embedder.mlp.0.", "t_embedder.mlp0.")
                    .replace("t_embedder.mlp.2.", "t_embedder.mlp2.")
                )
                arr = mx.array(f.get_tensor(k))
                if not any(s in mk for s in ("norm",)):
                    arr = arr.astype(dtype)
                else:
                    arr = arr.astype(mx.float32)
                weights.append((mk, arr))
        model.load_weights(weights, strict=True)
        mx.eval(model.parameters())
        model.eval()
        return model

    def __call__(self, x: mx.array, time: mx.array, cond: mx.array) -> mx.array:
        dtype = self.x_embedder.weight.dtype
        t = self.t_embedder(time.astype(dtype))
        h = mx.concatenate([t, self.x_embedder(x.astype(dtype))], axis=1)
        c = cond.astype(dtype)
        skips = []
        for idx, layer in enumerate(self.layers):
            skip_val = skips.pop() if idx > self.midpoint else None
            h = layer(h, c, skip_value=skip_val)
            if idx < self.midpoint:
                skips.append(h)
        return self.out_proj(self.output_norm(h)[:, 1:])


class DecoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, ratio: int = 4, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim ** -0.5
        self.attention_norm = nn.LayerNorm(width, eps=eps)
        self.packed = nn.Linear(width, 3 * width, bias=False)
        self.query_norm = nn.LayerNorm(self.head_dim, eps=eps)
        self.key_norm = nn.LayerNorm(self.head_dim, eps=eps)
        self.output = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width, eps=eps)
        self.ff = VecMLP(width, ratio)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, w = x.shape
        projs = self.packed(self.attention_norm(x)).reshape(b, n, self.heads, 3 * self.head_dim)
        q, k, v = mx.split(projs, 3, axis=-1)
        q = self.query_norm(q).astype(v.dtype).transpose(0, 2, 1, 3)
        k = self.key_norm(k).astype(v.dtype).transpose(0, 2, 1, 3)
        vt = v.transpose(0, 2, 1, 3)
        att = mx.fast.scaled_dot_product_attention(q, k, vt, scale=self.scale)
        x = x + self.output(att.transpose(0, 2, 1, 3).reshape(b, n, w))
        return x + self.ff(self.ff_norm(x))


def _attend_region(queries: mx.array, keys: mx.array, values: mx.array, stride: int, divisor: int) -> mx.array:
    # queries: (B, Q, H, D), keys/values: (B, K, H, D)
    b, q_len, h, d = queries.shape
    k_len = keys.shape[1]
    k_sel = max(1, k_len // divisor)
    q_sub = queries[:, ::stride].transpose(0, 2, 1, 3)  # (B, H, Qs, D)
    k_t = keys.transpose(0, 2, 3, 1)  # (B, H, D, K)
    corr = mx.matmul(q_sub, k_t).mean(axis=2)  # (B, H, K)
    # argpartition gives top-k indices cleanly; gather top k_sel along K axis.
    ranks = mx.argpartition(-corr, kth=min(k_sel - 1, k_len - 1), axis=-1)[..., :k_sel]  # (B, H, k_sel)
    idx = ranks.transpose(0, 2, 1)[..., None]  # (B, k_sel, H, 1)
    sel_k = mx.take_along_axis(keys, mx.broadcast_to(idx, (b, k_sel, h, d)), axis=1).astype(values.dtype)
    sel_v = mx.take_along_axis(values, mx.broadcast_to(idx, (b, k_sel, h, d)), axis=1)
    att = mx.fast.scaled_dot_product_attention(
        queries.astype(values.dtype).transpose(0, 2, 1, 3),
        sel_k.transpose(0, 2, 1, 3),
        sel_v.transpose(0, 2, 1, 3),
        scale=d ** -0.5,
    )
    return att.transpose(0, 2, 1, 3)


class GeoDecoder(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        ratio: int = 4,
        eps: float = 1e-6,
        num_frequencies: int = 8,
        readout_eps: float = 1e-5,
        key_divisor: int = 3,
        coarse_stride: int = 100,
        fine_stride: int = 50,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.num_freqs = num_frequencies
        self.key_divisor = key_divisor
        self.coarse_stride = coarse_stride
        self.fine_stride = fine_stride
        self._freqs = mx.power(2.0, mx.arange(num_frequencies, dtype=mx.float32))
        in_dim = 3 * (2 * num_frequencies + 1)
        self.coordinate_input = nn.Linear(in_dim, width)
        self.coordinate_norm = nn.LayerNorm(width, eps=eps)
        self.norm0 = nn.LayerNorm(width, eps=eps)
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.query_norm = nn.LayerNorm(self.head_dim, eps=eps)
        self.key_norm = nn.LayerNorm(self.head_dim, eps=eps)
        self.output = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.ff = VecMLP(width, ratio)
        self.out_norm = nn.LayerNorm(width, eps=readout_eps)
        self.out_linear = nn.Linear(width, 1)

    def _fourier(self, xyz: mx.array) -> mx.array:
        angles = (xyz[..., None].astype(mx.float32) * self._freqs).reshape(*xyz.shape[:-1], -1)
        return mx.concatenate([xyz.astype(mx.float32), mx.sin(angles), mx.cos(angles)], axis=-1)

    def __call__(self, xyz: mx.array, shape_features: mx.array, region_sizes: list[int] | None = None) -> mx.array:
        b, q_len, _ = xyz.shape
        dtype = shape_features.dtype
        feat = self.coordinate_input(self._fourier(xyz).astype(dtype))
        q = self.query_norm(self.query(self.coordinate_norm(feat)).reshape(b, q_len, self.heads, self.head_dim))
        kv = self.key_value(self.norm0(shape_features)).reshape(b, shape_features.shape[1], self.heads, 2 * self.head_dim)
        k, v = mx.split(kv, 2, axis=-1)
        k = self.key_norm(k)
        if region_sizes is None:
            att = _attend_region(q, k, v, self.coarse_stride, self.key_divisor)
        else:
            parts = []
            off = 0
            for sz in region_sizes:
                # Evaluate each spatial bin eagerly to prevent retaining all 216 bins
                # of argpartition/take_along_axis/SDPA intermediates in one lazy graph.
                part_att = _attend_region(q[:, off : off + sz], k, v, self.fine_stride, self.key_divisor)
                mx.eval(part_att)
                parts.append(part_att)
                off += sz
            att = mx.concatenate(parts, axis=1)
        feat = feat + self.output(att.reshape(b, q_len, -1))
        feat = feat + self.ff(self.norm1(feat))
        return self.out_linear(self.out_norm(feat)).squeeze(-1)


class ShapeVAEDecoderMLX(nn.Module):
    def __init__(self, arch: dict, norm_eps: float = 1e-6):
        super().__init__()
        width = arch["width"]
        heads = arch["heads"]
        ratio = arch["mlp_ratio"]
        self.x_embedder = nn.Linear(arch["latent_dim"], width)
        self.transformer = [DecoderBlock(width, heads, ratio, norm_eps) for _ in range(arch["depth"])]
        self.field = GeoDecoder(
            width=width,
            heads=heads,
            ratio=ratio,
            eps=norm_eps,
            num_frequencies=arch["num_frequencies"],
            readout_eps=arch["readout_eps"],
            key_divisor=arch["key_divisor"],
            coarse_stride=arch["coarse_stride"],
            fine_stride=arch["fine_stride"],
        )

    @classmethod
    def from_safetensors(cls, path: str | Path, arch: dict, *, dtype: mx.Dtype = mx.float16) -> "ShapeVAEDecoderMLX":
        model = cls(arch)
        weights = []
        with safe_open(str(path), framework="np", device="cpu") as f:
            for k in sorted(f.keys()):
                mk = (
                    k.replace(".ff.0.", ".ff.fc0.")
                    .replace(".ff.2.", ".ff.fc2.")
                    .replace("field.outlayer.0.", "field.out_norm.")
                    .replace("field.outlayer.1.", "field.out_linear.")
                )
                arr = mx.array(f.get_tensor(k))
                arr = arr.astype(mx.float32) if "norm" in mk else arr.astype(dtype)
                weights.append((mk, arr))
        model.load_weights(weights, strict=True)
        mx.eval(model.parameters())
        model.eval()
        return model

    def __call__(self, latents: mx.array) -> mx.array:
        x = self.x_embedder(latents.astype(self.x_embedder.weight.dtype))
        for blk in self.transformer:
            x = blk(x)
        mx.eval(x)
        return x


def _surface_band_np(grid: np.ndarray, level: float, width: float) -> np.ndarray:
    sign = np.sign(grid + level)
    band = np.abs(grid) < width
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, grid.shape[axis] - 1)
        sl1[axis] = slice(1, grid.shape[axis])
        crossing = sign[tuple(sl0)] != sign[tuple(sl1)]
        band[tuple(sl0)] |= crossing
        band[tuple(sl1)] |= crossing
    return band


def _batches(counts: list[int], budget: int):
    batch = []
    size = 0
    for c in counts:
        if batch and size + c >= budget:
            yield batch
            batch, size = [], 0
        batch.append(c)
        size += c
    if batch:
        yield batch


@dataclass
class SurfaceGridMLX:
    resolution: int
    min_resolution: int
    tiles_per_axis: int
    query_budget: int
    spatial_bins: int
    bounds: float
    band_width: float
    iso_level: float

    def _coarse(self, field: GeoDecoder, shape_features: mx.array, tile: int) -> np.ndarray:
        n = self.tiles_per_axis
        side = n * tile
        axis = np.linspace(-self.bounds, self.bounds, side, dtype=np.float32)
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        xyz = np.stack([gx, gy, gz], axis=-1)
        blocks = xyz.reshape(n, tile, n, tile, n, tile, 3).transpose(0, 2, 4, 1, 3, 5, 6).reshape(n**3, tile**3, 3)
        step = max(1, self.query_budget // (tile**3))
        vals = []
        for st in range(0, len(blocks), step):
            batch = mx.array(blocks[st : st + step], dtype=shape_features.dtype)
            sf = mx.broadcast_to(shape_features, (batch.shape[0], shape_features.shape[1], shape_features.shape[2]))
            v = mx.tanh(field(batch, sf))
            mx.eval(v)
            vals.append(np.array(v, dtype=np.float32))
            del batch, sf, v
        mx.clear_cache()
        ordered = np.concatenate(vals, axis=0).reshape(n, n, n, tile, tile, tile).transpose(0, 3, 1, 4, 2, 5)
        return ordered.reshape(side, side, side)

    def _refine(self, grid: np.ndarray, field: GeoDecoder, shape_features: mx.array, final: bool) -> np.ndarray:
        size = 2 * grid.shape[0] - 1
        band = _surface_band_np(grid, self.iso_level, self.band_width)
        seeds = np.zeros((size, size, size), dtype=bool)
        seeds[::2, ::2, ::2] = band if final else maximum_filter(band, size=3, mode="constant", cval=False)
        dil = maximum_filter(seeds, size=5 if final else 3, mode="constant", cval=False)
        sel = np.nonzero(dil)
        # Nearest-neighbor upsample matching F.interpolate(mode="nearest").
        idx_map = np.minimum((np.arange(size) * grid.shape[0]) // size, grid.shape[0] - 1)
        result = grid[idx_map][:, idx_map][:, :, idx_map].copy()
        if len(sel[0]) == 0:
            return result
        xyz = np.stack(sel, axis=-1).astype(np.float32) * (2.0 * self.bounds / (size - 1)) - self.bounds
        low = xyz.min(axis=0)
        span = np.maximum(xyz.max(axis=0) - low, np.finfo(np.float32).tiny)
        n = self.spatial_bins
        bins = np.floor((xyz - low) / span * (n - 0.001)).astype(np.int64)
        keys = (bins[:, 0] * n + bins[:, 1]) * n + bins[:, 2]
        order = np.argsort(keys, kind="stable")
        labels = keys[order]
        _, counts = np.unique(labels, return_counts=True)
        points = xyz[order]
        vals = np.empty(len(order), dtype=np.float32)
        batches = []
        off = 0
        for batch in _batches(counts.tolist(), self.query_budget):
            end = off + sum(batch)
            batches.append((off, end, batch))
            off = end
        for st, en, batch in sorted(batches, key=lambda x: x[1] - x[0], reverse=True):
            pts = mx.array(points[st:en][None], dtype=shape_features.dtype)
            v = mx.tanh(field(pts, shape_features, region_sizes=batch))[0]
            mx.eval(v)
            vals[order[st:en]] = np.array(v, dtype=np.float32)
            del pts, v
            mx.clear_cache()
        result[sel] = vals
        return result

    def sample(self, field: GeoDecoder, shape_features: mx.array) -> np.ndarray:
        coarse = self.resolution
        depth = 0
        while coarse // 2 >= self.min_resolution:
            coarse //= 2
            depth += 1
        tile = round(coarse / self.tiles_per_axis)
        grid = self._coarse(field, shape_features, tile)
        for level in range(depth):
            grid = self._refine(grid, field, shape_features, final=level + 1 == depth)
            print(f"[vecshape_grid] level {level + 1}/{depth} -> shape={grid.shape}", flush=True)
        return grid

    def extract(self, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        verts, faces, _, _ = marching_cubes(-grid.astype(np.float32), level=self.iso_level, method="lewiner")
        verts = verts.astype(np.float64) / (self.resolution + 1) * (2.0 * self.bounds) - self.bounds
        return verts.astype(np.float32), np.ascontiguousarray(faces[:, [2, 1, 0]], dtype=np.int32)
