"""Sparse Marching Cubes and C++20 hole filling (zero CUDA)."""

from __future__ import annotations

import base64
import warnings

import numpy as np
from skimage.measure._marching_cubes_lewiner_luts import CASESCLASSIC

from ..kernels.native_ops import fill_holes_native


def _group_edges(faces: np.ndarray, num_vertices: int):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0).astype(np.int32)
    mn = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    mx_v = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    keys = mn * int(num_vertices) + mx_v
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    unique_keys, start_idx, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    # Find minimum original edge index per group.
    first = np.minimum.reduceat(order, start_idx)
    return edges, unique_keys, counts, first


def fill_holes_cpu(vertices: np.ndarray, faces: np.ndarray, *, max_edge_length: float = 0.30) -> np.ndarray:
    """1:1 port of upstream fill_holes_torch calling native C++20 ear-clipper."""
    if len(faces) == 0:
        return faces
    num_vertices = len(vertices)
    edges, unique, counts, first = _group_edges(faces, num_vertices)
    nf = len(faces)
    face_ids = first[counts == 1] % nf
    ids, number = np.unique(face_ids, return_counts=True)
    keep = np.ones((nf,), dtype=bool)
    keep[ids[number == 2]] = False
    keep[first[counts > 2] % nf] = False
    if not keep.all():
        faces = faces[keep]
        if len(faces) == 0:
            return faces
        edges, unique, counts, first = _group_edges(faces, num_vertices)
        nf = len(faces)

    boundary = first[counts == 1]
    if len(boundary) == 0:
        return faces
    _, inv, bcounts = np.unique(boundary % nf, return_inverse=True, return_counts=True)
    boundary_edges = edges[boundary[bcounts[inv] < 3]][:, [1, 0]]
    if len(boundary_edges) == 0:
        return faces
    unique_edges = np.stack([unique // num_vertices, unique % num_vertices], axis=1).astype(np.int32)
    filled = fill_holes_native(vertices, boundary_edges, unique_edges, max_edge_length=max_edge_length)
    if len(filled) == 0:
        return faces
    if filled.min() < 0 or filled.max() >= num_vertices:
        raise RuntimeError("Hole filling returned an invalid vertex index.")
    return np.concatenate([faces, filled.astype(faces.dtype)], axis=0)


def _surface_cells(keys: np.ndarray, sdf: np.ndarray, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    r = int(resolution)
    offsets = np.array([0, 1, r + 1, r, r * r, r * r + 1, r * r + r + 1, r * r + r], dtype=np.int64)
    bits = (1 << np.arange(8, dtype=np.int64))
    n = len(keys)
    cells_list, cases_list = [], []
    chunk = 131072
    for st in range(0, n, chunk):
        origins = keys[st : st + chunk]
        nbrs = origins[:, None] + offsets[None, :]
        idx = np.clip(np.searchsorted(keys, nbrs), 0, n - 1)
        present = (keys[idx] == nbrs).all(axis=1)
        case = ((sdf[idx] < 0.0).astype(np.int64) * bits[None, :]).sum(axis=1)
        active = present & (case != 0) & (case != 255)
        if active.any():
            cells_list.append(idx[active])
            cases_list.append(case[active])
    if not cells_list:
        return np.empty((0, 8), dtype=np.int64), np.empty((0,), dtype=np.int64)
    return np.concatenate(cells_list, axis=0), np.concatenate(cases_list, axis=0)


def sparse_mc_infer(
    latent_sdf: np.ndarray,
    latent_index: np.ndarray,
    voxel_size: int,
    patch_size: int,
    mc_threshold: float,
    *,
    fill_holes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """1:1 port of upstream direct3d.utils.sparse_mc.sparse_mc_infer."""
    if len(latent_index) == 0:
        raise ValueError("The sparse SDF is empty.")
    origins = latent_index.astype(np.int64) * patch_size
    i = np.arange(patch_size**3, dtype=np.int64)
    ox, oy, oz = i // (patch_size**2), (i // patch_size) % patch_size, i % patch_size
    r = int(voxel_size)
    base = origins[:, 0] * (r * r) + origins[:, 1] * r + origins[:, 2]
    delta = ox * (r * r) + oy * r + oz
    keys = base[:, None] + delta[None, :]
    valid = (
        (origins[:, 0:1] + ox[None, :] >= 0)
        & (origins[:, 0:1] + ox[None, :] < r - 1)
        & (origins[:, 1:2] + oy[None, :] >= 0)
        & (origins[:, 1:2] + oy[None, :] < r - 1)
        & (origins[:, 2:3] + oz[None, :] >= 0)
        & (origins[:, 2:3] + oz[None, :] < r - 1)
    )
    keys_flat = keys[valid]
    if len(keys_flat) == 0:
        raise ValueError("No SDF samples fall inside the voxel grid.")
    order = np.argsort(keys_flat)
    keys_sorted = keys_flat[order]
    sdf_sorted = latent_sdf.reshape(valid.shape)[valid][order].astype(np.float32) - np.float32(mc_threshold)
    del keys, valid, keys_flat, order

    cubes, case_ids = _surface_cells(keys_sorted, sdf_sorted, r)
    if len(cubes) == 0:
        raise ValueError("No surface crosses the requested marching cubes threshold.")

    shape, encoded = CASESCLASSIC
    table = np.frombuffer(base64.b64decode(encoded), dtype=np.int8).reshape(shape)
    edges = np.array(
        [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]],
        dtype=np.int64,
    )
    rows = table[case_ids]
    owners, slots = np.nonzero(rows >= 0)
    ends = edges[rows[owners, slots].astype(np.int64)]
    ends = cubes[owners[:, None], ends]
    n = len(keys_sorted)
    pair_keys = np.minimum(ends[:, 0], ends[:, 1]) * n + np.maximum(ends[:, 0], ends[:, 1])
    unique_pairs, faces_flat = np.unique(pair_keys, return_inverse=True)
    a, b = unique_pairs // n, unique_pairs % n

    def _positions(idxs: np.ndarray) -> np.ndarray:
        k = keys_sorted[idxs]
        return np.stack([k // (r * r), (k // r) % r, k % r], axis=1).astype(np.float32)

    sa, sb = sdf_sorted[a], sdf_sorted[b]
    denom = np.where(np.abs(sa - sb) < 1e-12, 1e-12, sa - sb)
    t = (sa / denom)[:, None]
    pa, pb = _positions(a), _positions(b)
    verts = (pa + t * (pb - pa)) / float(r - 1) - 0.5
    faces = faces_flat.reshape(-1, 3).astype(np.int32)
    del cubes, case_ids, sdf_sorted, keys_sorted, unique_pairs

    if fill_holes:
        try:
            faces = fill_holes_cpu(verts, faces, max_edge_length=0.30)
        except Exception as err:
            warnings.warn(f"Hole filling failed: {err}", RuntimeWarning, stacklevel=2)
    return verts.astype(np.float32), faces.astype(np.int32)
