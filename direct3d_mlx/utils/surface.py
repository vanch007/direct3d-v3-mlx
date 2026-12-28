"""Sparse surface coverage, 8³ block table, and surface-aware color interpolation (NumPy + C++20)."""

from __future__ import annotations

import numpy as np
import trimesh

from ..config import TEXTURE_RESOLUTIONS
from ..kernels.native_ops import surface_cover_native, surface_cover_triangle_bits


def _coordinates(cell: np.ndarray, resolution: int) -> np.ndarray:
    r = int(resolution)
    return np.stack([cell // (r * r), (cell // r) % r, cell % r], axis=-1)


def _closest_bary(tri: np.ndarray, point: np.ndarray) -> np.ndarray:
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e, g = b - a, c - a
    n = np.cross(e, g)
    den = np.maximum((n * n).sum(axis=1), 1e-30)
    v = point - a
    u = (np.cross(v, g) * n).sum(axis=1) / den
    w = (np.cross(e, v) * n).sum(axis=1) / den
    bary = np.stack([1.0 - u - w, u, w], axis=1)
    bad = np.flatnonzero(bary.min(axis=1) < 0.0)
    if len(bad):
        first = tri[bad]
        edges = np.roll(first, -1, axis=1) - first
        dist = point[bad, None, :] - first
        t = np.clip((dist * edges).sum(axis=2) / np.maximum((edges * edges).sum(axis=2), 1e-30), 0.0, 1.0)
        d2 = ((dist - t[..., None] * edges) ** 2).sum(axis=2)
        which = d2.argmin(axis=1)
        s = t[np.arange(len(bad)), which]
        fix = np.zeros_like(bary[bad])
        fix[np.arange(len(bad)), which] = 1.0 - s
        fix[np.arange(len(bad)), (which + 1) % 3] = s
        bary[bad] = fix
    return bary.astype(np.float32)


def _group_winner(value: np.ndarray, grp: np.ndarray, n: int, maximum: bool) -> np.ndarray:
    if maximum:
        extreme = np.full((n,), -np.inf, dtype=np.float64)
        np.maximum.at(extreme, grp, value)
    else:
        extreme = np.full((n,), np.inf, dtype=np.float64)
        np.minimum.at(extreme, grp, value)
    idx = np.arange(len(value), dtype=np.int64)
    best = np.full((n,), len(value), dtype=np.int64)
    match = value == extreme[grp]
    np.minimum.at(best, grp[match], idx[match])
    return best


class _BlockTable:
    def __init__(self, keys: np.ndarray, resolution: int):
        self.resolution = int(resolution)
        self.width = self.resolution // 8
        block, slot = self._split(keys)
        active, rows = np.unique(block, return_inverse=True)
        self.directory = np.zeros((self.width**3,), dtype=np.int32)
        self.directory[active] = np.arange(1, len(active) + 1, dtype=np.int32)
        self.blocks = np.full((len(active) + 1, 512), -1, dtype=np.int32)
        self.blocks[rows + 1, slot] = np.arange(len(keys), dtype=np.int32)

    def _split(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = keys.astype(np.int64)
        r = self.resolution
        x, y, z = k // (r * r), (k // r) % r, k % r
        block = ((x >> 3) * self.width + (y >> 3)) * self.width + (z >> 3)
        slot = (x & 7) * 64 + (y & 7) * 8 + (z & 7)
        return block, slot

    def __getitem__(self, keys: np.ndarray) -> np.ndarray:
        block, slot = self._split(keys)
        return self.blocks[self.directory[block], slot]


def normalize_mesh(mesh: trimesh.Trimesh) -> np.ndarray:
    if len(mesh.faces) == 0:
        raise ValueError("Mesh has no triangles")
    low, high = mesh.bounds
    extent = float((high - low).max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid mesh bounds")
    center = (high + low) * 0.5
    scale = 0.99999 / extent
    return ((mesh.vertices - center) * scale).astype(np.float32) + np.float32(0.5)


_CUBE_BITS = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.int64)
_NEIGHBOR_OFFSETS = np.stack(
    np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), np.arange(-2, 3), indexing="ij"), axis=-1
).reshape(-1, 3).astype(np.int64)


class SurfaceCPU:
    """1:1 NumPy + C++20 port of upstream direct3d.texture.surface.Surface."""

    def __init__(self, mesh: trimesh.Trimesh, resolution: int = 1024):
        if type(resolution) is not int or resolution not in TEXTURE_RESOLUTIONS:
            raise ValueError(f"Unsupported texture resolution {resolution!r}")
        self.resolution = resolution
        self.mesh = mesh
        self.xyz = normalize_mesh(mesh)
        self.tri = np.ascontiguousarray(self.xyz[mesh.faces], dtype=np.float32)
        a, b, c = self.tri[:, 0], self.tri[:, 1], self.tri[:, 2]
        cross = np.cross(b - a, c - a)
        norm = np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-30)
        self.normal = (cross / norm).astype(np.float32)
        keys, points, normals = self._get_owners()
        self.keys = keys
        self.owner_point = points
        self.owner_normal = normals
        self.coords = _coordinates(keys, resolution).astype(np.int32)
        self.table = _BlockTable(keys, resolution)

    def _get_owners(self):
        r = self.resolution
        counts = surface_cover_native(self.tri, r)
        total = int(counts.sum())
        pair_limit = 10_000_000 * (r // 256) ** 2
        if total > pair_limit:
            raise ValueError(f"{r} surface candidate budget exceeded ({total} > {pair_limit})")
        if total == 0:
            raise ValueError("Mesh produced no active texture voxels")
        offsets = np.cumsum(counts, dtype=np.int64) - counts
        pairs = surface_cover_native(self.tri, r, offsets, total)
        pairs.sort()
        bits = surface_cover_triangle_bits()
        mask = (1 << bits) - 1

        chunk_size = 2**21
        cuts = []
        if len(pairs) > chunk_size:
            starts = (pairs[chunk_size::chunk_size] >> bits) << bits
            cuts = np.searchsorted(pairs, starts).tolist()
        all_keys, all_pts, all_nrm = [], [], []
        st = 0
        for en in [*cuts, len(pairs)]:
            if en <= st:
                continue
            chunk = pairs[st:en]
            tid = (chunk & mask).astype(np.int64)
            cell = (chunk >> bits).astype(np.int64)
            k, p, n = self._select_owners(tid, cell)
            all_keys.append(k)
            all_pts.append(p)
            all_nrm.append(n)
            st = en
        return np.concatenate(all_keys), np.concatenate(all_pts), np.concatenate(all_nrm)

    def _select_owners(self, tid: np.ndarray, cell: np.ndarray):
        r = self.resolution
        bary = np.empty((len(cell), 3), dtype=np.float32)
        centers = (_coordinates(cell, r).astype(np.float32) + 0.5) / float(r)
        for i in range(0, len(cell), 131072):
            s = slice(i, i + 131072)
            bary[s] = _closest_bary(self.tri[tid[s]], centers[s])
        pos = (self.tri[tid] * bary[:, :, None]).sum(axis=1)
        # cell is already sorted ascending.
        changes = np.flatnonzero(cell[1:] != cell[:-1]) + 1
        starts = np.concatenate([[0], changes])
        keys = cell[starts]
        grp = np.repeat(np.arange(len(keys), dtype=np.int64), np.diff(np.concatenate([starts, [len(cell)]])))
        off = pos * float(r) - (_coordinates(cell, r).astype(np.float32) + 0.5)
        dist2 = (off * off).sum(axis=1)
        near = _group_winner(dist2.astype(np.float64), grp, len(keys), False)
        anchor = self.normal[tid[near[grp]]]
        alignment = (self.normal[tid] * anchor).sum(axis=1)
        opposed = alignment < -0.995
        if opposed.any():
            ambiguous = np.zeros((len(keys),), dtype=bool)
            ambiguous[grp[opposed]] = True
            parallel = ambiguous[grp] & (np.abs(alignment) > 0.995)
            first = np.full((len(keys),), len(self.tri), dtype=np.int64)
            np.minimum.at(first, grp[parallel], tid[parallel])
            alternate = self.normal[np.minimum(first, len(self.tri) - 1)]
            anchor = np.where(ambiguous[grp, None], alternate[grp], anchor)
        depth = (off * anchor).sum(axis=1)
        lateral = np.sqrt(np.maximum(dist2 - depth * depth, 0.0))
        chosen = _group_winner((depth - 2.0 * lateral).astype(np.float64), grp, len(keys), True)
        return keys, pos[chosen].astype(np.float32), self.normal[tid[chosen]].astype(np.float32)

    def interpolate(self, colors: np.ndarray, faces: np.ndarray, bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = self.resolution
        points = (self.tri[faces] * bary[..., None]).sum(axis=1)
        grid = points * float(r) - 0.5
        normal = self.normal[faces]
        base = np.floor(grid).astype(np.int64)
        frac = grid - base
        ix = base[:, None, :] + _CUBE_BITS[None, :, :]
        ok = ((ix >= 0) & (ix < r)).all(axis=-1)
        ixc = np.clip(ix, 0, r - 1)
        ids = self.table[(ixc[..., 0] * r + ixc[..., 1]) * r + ixc[..., 2]].astype(np.int64)
        ok &= ids >= 0
        ids_safe = np.maximum(ids, 0)
        w = np.where(_CUBE_BITS[None, :, :].astype(bool), frac[:, None, :], 1.0 - frac[:, None, :]).prod(axis=-1) * ok
        delta = self.owner_point[ids_safe] * float(r) - (grid[:, None, :] + 0.5)
        height = (delta * normal[:, None, :]).sum(axis=-1)
        nbr_n = self.owner_normal[ids_safe]
        align = (nbr_n * normal[:, None, :]).sum(axis=-1)
        w *= (align > 0.35) & (np.abs(height) < 0.45)
        supported = w.sum(axis=1) > 1e-8
        gap = np.abs(height + (delta * nbr_n).sum(axis=-1)) * 0.5
        err = np.maximum(gap - 0.0625, 0.0) + np.maximum(0.8 - align, 0.0) * 0.5
        w /= (1.0 + (err * 16.0) ** 2) ** 2
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-20)
        rgb = (colors[ids_safe] * w[..., None]).sum(axis=1)

        missing = np.flatnonzero(~supported)
        if len(missing):
            rgb[missing], supported[missing] = self._recover_surface(colors, grid[missing], normal[missing])
        return rgb.astype(np.float32), supported

    def _recover_surface(self, colors: np.ndarray, grid: np.ndarray, normal: np.ndarray):
        r = self.resolution
        rgb = np.empty((len(grid), colors.shape[1]), dtype=np.float32)
        ok = np.empty((len(grid),), dtype=bool)
        for st in range(0, len(grid), 4096):
            sl = slice(st, st + 4096)
            p = grid[sl, None, :] + 0.5
            cells = np.floor(p).astype(np.int64) + _NEIGHBOR_OFFSETS[None, :, :]
            inside = ((cells >= 0) & (cells < r)).all(axis=-1)
            cc = np.clip(cells, 0, r - 1)
            ids = self.table[(cc[..., 0] * r + cc[..., 1]) * r + cc[..., 2]].astype(np.int64)
            valid = inside & (ids >= 0)
            ids_safe = np.maximum(ids, 0)
            delta = self.owner_point[ids_safe] * float(r) - p
            other = self.owner_normal[ids_safe]
            align = (other * normal[sl, None, :]).sum(axis=-1)
            height = (delta * normal[sl, None, :]).sum(axis=-1)
            dist2 = (delta * delta).sum(axis=-1)
            valid &= (dist2 <= 8.0) & (align > 0.0) & (np.abs(height) < 0.45)
            cost = dist2 + 4.0 * (height**2 + (delta * other).sum(axis=-1) ** 2) + 2.0 * (1.0 - align)
            cost = np.where(valid, cost, 1e4)
            weights = np.exp((cost.min(axis=1, keepdims=True) - cost) * 2.0) * valid
            total = weights.sum(axis=1, keepdims=True)
            rgb[sl] = (colors[ids_safe] * (weights / np.maximum(total, 1.0))[..., None]).sum(axis=1)
            ok[sl] = total[:, 0] > 0.0
        missing = np.flatnonzero(~ok)
        if len(missing):
            rgb[missing], ok[missing] = self._masked_trilinear(colors, grid[missing])
        return rgb, ok

    def _masked_trilinear(self, colors: np.ndarray, grid: np.ndarray):
        r = self.resolution
        base = np.floor(grid).astype(np.int64)
        frac = (grid - base)[:, None, :]
        corners = np.clip(base[:, None, :] + _CUBE_BITS[None, :, :], 0, r - 1)
        ids = self.table[(corners[..., 0] * r + corners[..., 1]) * r + corners[..., 2]].astype(np.int64)
        w = np.where(_CUBE_BITS[None, :, :].astype(bool), frac, 1.0 - frac).prod(axis=-1) * (ids >= 0)
        total = w.sum(axis=1, keepdims=True)
        rgb = (colors[np.maximum(ids, 0)] * w[..., None]).sum(axis=1)
        return rgb / np.maximum(total, 1e-8), total[:, 0] > 1e-8
