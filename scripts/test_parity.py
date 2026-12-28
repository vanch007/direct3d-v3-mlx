#!/usr/bin/env python3
"""Parity and correctness unit tests for Metal & C++20 kernels and MLX modules."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from direct3d_mlx.kernels.metal_attention import (
    build_window_blocks,
    varlen_self_attention_metal,
    varlen_self_attention_ref,
)
from direct3d_mlx.kernels.metal_voxel import voxelize_patches_metal
from direct3d_mlx.kernels.native_ops import (
    fill_holes_native,
    surface_cover_native,
    surface_cover_triangle_bits,
    uv_rasterize_native,
)
from direct3d_mlx.utils.sparse_mc import sparse_mc_infer
from direct3d_mlx.utils.surface import SurfaceCPU
from direct3d_mlx.utils.bake import bake_texture_cpu


def test_metal_varlen_attention() -> None:
    rng = np.random.default_rng(0)
    seq_lens = [1, 3, 17, 32, 33, 129, 257]
    m = sum(seq_lens)
    h, d = 8, 96
    for dtype in (mx.float16, mx.bfloat16):
        q = mx.array(rng.standard_normal((m, h, d)).astype(np.float32), dtype=dtype)
        k = mx.array(rng.standard_normal((m, h, d)).astype(np.float32), dtype=dtype)
        v = mx.array(rng.standard_normal((m, h, d)).astype(np.float32), dtype=dtype)
        blocks = mx.array(build_window_blocks(seq_lens, q_per_tg=4), dtype=mx.int32)
        out_m = varlen_self_attention_metal(q, k, v, blocks)
        out_r = varlen_self_attention_ref(q, k, v, seq_lens)
        mx.eval(out_m, out_r)
        diff = np.abs(np.array(out_m.astype(mx.float32)) - np.array(out_r.astype(mx.float32)))
        tol = 5e-3 if dtype == mx.float16 else 2.5e-2
        assert diff.max() < tol, f"{dtype} max diff {diff.max()} >= {tol}"
        print(f"[PASS] metal_varlen_attention ({dtype}): max_err={diff.max():.6f}, mean_err={diff.mean():.6f}")

    # Perf microbench on 50k tokens with mixed window lengths.
    seq_lens_big = [256] * 40 + [1024] * 20 + [4096] * 4 + [1928]
    mb = sum(seq_lens_big)
    qb = mx.random.normal((mb, h, d), dtype=mx.bfloat16)
    kb = mx.random.normal((mb, h, d), dtype=mx.bfloat16)
    vb = mx.random.normal((mb, h, d), dtype=mx.bfloat16)
    bl = mx.array(build_window_blocks(seq_lens_big, q_per_tg=4), dtype=mx.int32)
    mx.eval(qb, kb, vb, bl)
    # warmup
    o = varlen_self_attention_metal(qb, kb, vb, bl)
    mx.eval(o)
    t0 = time.perf_counter()
    o = varlen_self_attention_metal(qb, kb, vb, bl)
    mx.eval(o)
    dt = (time.perf_counter() - t0) * 1000
    print(f"[BENCH] metal_varlen_attention (N={mb}, H=8, D=96, bf16): {dt:.1f} ms")


def test_metal_voxelizer() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
    v = np.asarray(sphere.vertices, dtype=np.float32) * 1.9
    f = np.asarray(sphere.faces, dtype=np.int32)
    for res in (512, 1024, 1536):
        t0 = time.perf_counter()
        coords = voxelize_patches_metal(v, f, dim=res, patch_size=8)
        dt = (time.perf_counter() - t0) * 1000
        assert coords.ndim == 2 and coords.shape[1] == 4 and len(coords) > 0
        assert coords[:, 1:].min() >= 0 and coords[:, 1:].max() < res // 8
        print(f"[PASS] metal_voxelizer (dim={res}): {len(coords)} patches in {dt:.1f} ms")


def test_fill_holes_native() -> None:
    # Square quad loop with one missing cap.
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32) * 0.1
    bedges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    uedges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int32)
    tris = fill_holes_native(verts, bedges, uedges, max_edge_length=0.3)
    assert tris.shape == (2, 3), f"Expected 2 triangles, got {tris.shape}"
    # Oversized edge must be rejected.
    verts_big = verts * 10.0
    tris_big = fill_holes_native(verts_big, bedges, uedges, max_edge_length=0.3)
    assert len(tris_big) == 0, f"Expected 0 triangles for oversized loop, got {len(tris_big)}"
    print(f"[PASS] fill_holes_native: capped 4-loop into {len(tris)} tris; rejected oversized loop")


def test_surface_cover_and_bake() -> None:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.45)
    t0 = time.perf_counter()
    surf = SurfaceCPU(mesh, resolution=256)
    dt = (time.perf_counter() - t0) * 1000
    assert len(surf.coords) > 0
    colors = np.clip((surf.coords.astype(np.float32) / 255.0), 0.0, 1.0)
    t1 = time.perf_counter()
    textured = bake_texture_cpu(surf, colors, size=512)
    dt_b = (time.perf_counter() - t1) * 1000
    assert len(textured.faces) == len(mesh.faces)
    assert textured.visual.material.baseColorTexture is not None
    print(f"[PASS] surface_cover+bake (r=256, atlas=512): {len(surf.coords)} voxels in {dt:.1f} ms, bake in {dt_b:.1f} ms")


def test_uv_raster_overlap() -> None:
    # Two identical overlapping triangles -> must report conflict.
    uv = np.array([[0.1, 0.1], [0.8, 0.1], [0.1, 0.8]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    rast, conflicts = uv_rasterize_native(uv, faces, 64)
    assert (rast[..., 3] > 0).sum() > 0
    assert len(conflicts) > 0 and 0 in conflicts and 1 in conflicts
    # Non-overlapping adjacent triangles sharing diagonal -> zero conflicts.
    uv2 = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], dtype=np.float32)
    faces2 = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    rast2, conflicts2 = uv_rasterize_native(uv2, faces2, 64)
    assert (rast2[..., 3] > 0).sum() > 0
    assert len(conflicts2) == 0, f"Shared diagonal should not conflict, got {conflicts2[:10]}"
    print("[PASS] uv_raster_native: detects overlap & preserves watertight shared diagonal")


def test_sparse_mc() -> None:
    # Synthetic sphere SDF on 32^3 grid partitioned into 8^3 patches.
    res, p = 32, 8
    g = res // p
    coords = np.array([[x, y, z] for x in range(g) for y in range(g) for z in range(g)], dtype=np.int32)
    i = np.arange(p**3)
    ox, oy, oz = i // (p * p), (i // p) % p, i % p
    px = coords[:, 0:1] * p + ox[None, :]
    py = coords[:, 1:2] * p + oy[None, :]
    pz = coords[:, 2:3] * p + oz[None, :]
    dist = np.sqrt(((px / (res - 1) - 0.5) ** 2 + (py / (res - 1) - 0.5) ** 2 + (pz / (res - 1) - 0.5) ** 2))
    sdf = (dist - 0.3).astype(np.float32)
    v, f = sparse_mc_infer(sdf, coords, res, p, 0.0, fill_holes=True)
    assert len(v) > 100 and len(f) > 100
    print(f"[PASS] sparse_mc: extracted {len(v)} verts, {len(f)} faces")


if __name__ == "__main__":
    test_metal_varlen_attention()
    test_metal_voxelizer()
    test_fill_holes_native()
    test_uv_raster_overlap()
    test_surface_cover_and_bake()
    test_sparse_mc()
    print("ALL PARITY TESTS PASSED.")
