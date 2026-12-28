"""Fast self-contained smoke tests for direct3d-v3-mlx (no large weight download required)."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from direct3d_mlx import config
from direct3d_mlx.kernels.metal_attention import (
    VarlenWindowPlan,
    sdpa_fused_d128,
    varlen_self_attention_fused,
    varlen_self_attention_ref,
)
from direct3d_mlx.kernels.metal_voxel import mesh_patches_mlx, voxelize_patches_metal
from direct3d_mlx.kernels.native_ops import (
    ensure_built,
    fill_holes_native,
    surface_cover_native,
    surface_cover_triangle_bits,
    uv_rasterize_native,
)


def _naive_sdpa_np(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Reference float32 scaled dot-product attention for (B, H, L, D)."""
    d = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / math.sqrt(d)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return np.matmul(probs, v)


def _unit_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def test_native_dylibs_built_and_loaded() -> None:
    ensure_built()
    for name in ("libfill_holes.dylib", "libsurface_cover.dylib", "libuv_raster.dylib"):
        dylib = config.NATIVE_BUILD_DIR / name
        assert dylib.is_file(), f"Missing native library: {dylib}"
    assert surface_cover_triangle_bits() > 0


def test_native_fill_holes_caps_open_loop() -> None:
    # A simple square boundary loop in the XY plane (4 vertices, 4 boundary edges).
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    boundary_edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    unique_edges = boundary_edges.copy()
    new_tris = fill_holes_native(verts, boundary_edges, unique_edges)
    assert new_tris.ndim == 2 and new_tris.shape[1] == 3
    assert len(new_tris) == 2
    assert int(new_tris.min()) >= 0 and int(new_tris.max()) < len(verts)


def test_native_surface_cover_single_triangle() -> None:
    tri = np.array(
        [[[0.48, 0.48, 0.5], [0.52, 0.48, 0.5], [0.5, 0.52, 0.5]]],
        dtype=np.float32,
    )
    counts = surface_cover_native(tri, resolution=256)
    assert counts.shape == (1,)
    assert int(counts[0]) > 0
    total = int(counts[0])
    offsets = np.array([0], dtype=np.int64)
    pairs = surface_cover_native(tri, resolution=256, offsets=offsets, total=total)
    assert pairs.shape == (total,)


def test_native_uv_rasterize_single_triangle() -> None:
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    rast, conflicts = uv_rasterize_native(uv, faces, size=64)
    assert rast.shape == (64, 64, 4)
    assert rast.dtype == np.float32
    assert len(conflicts) == 0
    covered = rast[..., 3] > 0
    assert int(covered.sum()) > 100
    bary_sum = rast[..., 0][covered] + rast[..., 1][covered]
    assert np.all(bary_sum >= -1e-4) and np.all(bary_sum <= 1.0 + 1e-4)


def test_sdpa_fused_d96_to_d128_parity() -> None:
    rng = np.random.default_rng(42)
    q_np = rng.standard_normal((2, 4, 64, 96), dtype=np.float32)
    k_np = rng.standard_normal((2, 4, 64, 96), dtype=np.float32)
    v_np = rng.standard_normal((2, 4, 64, 96), dtype=np.float32)

    ref = _naive_sdpa_np(q_np, k_np, v_np)
    out = sdpa_fused_d128(mx.array(q_np), mx.array(k_np), mx.array(v_np))
    mx.eval(out)
    out_np = np.array(out, dtype=np.float32)

    assert out_np.shape == ref.shape
    max_err = float(np.max(np.abs(out_np - ref)))
    assert max_err < 1e-4, f"Unexpected FP32 SDPA error: {max_err}"


def test_varlen_self_attention_fused_parity() -> None:
    rng = np.random.default_rng(7)
    seq_lens = [17, 64, 150, 560]  # exercises bucketed + large unpadded paths
    total = sum(seq_lens)
    q = mx.array(rng.standard_normal((total, 4, 96), dtype=np.float32))
    k = mx.array(rng.standard_normal((total, 4, 96), dtype=np.float32))
    v = mx.array(rng.standard_normal((total, 4, 96), dtype=np.float32))

    plan = VarlenWindowPlan(seq_lens)
    out = varlen_self_attention_fused(q, k, v, plan)
    ref = varlen_self_attention_ref(q, k, v, seq_lens)
    mx.eval(out, ref)

    max_err = float(np.max(np.abs(np.array(out) - np.array(ref))))
    assert out.shape == (total, 4, 96)
    assert max_err < 1e-4, f"Unexpected varlen attention error: {max_err}"


def test_metal_voxelizer_smoke() -> None:
    verts, faces = _unit_cube_mesh()
    coords = voxelize_patches_metal(verts, faces, dim=64, patch_size=8)
    assert coords.ndim == 2 and coords.shape[1] == 4
    assert coords.dtype == np.int32
    assert len(coords) > 0
    assert np.all(coords[:, 0] == 0)
    assert np.all(coords[:, 1:] >= 0) and np.all(coords[:, 1:] < 8)

    patches = mesh_patches_mlx(verts, faces, resolution=64, patch_size=8, max_tokens=512)
    assert len(patches) > 0 and len(patches) <= 512
    assert patches.shape[1] == 4


def test_config_env_resolution_and_no_hardcoded_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DIRECT3D_MODELS_DIR", str(tmp_path))
    assert config.resolve_models_root() == tmp_path.resolve()

    explicit = tmp_path / "explicit_models"
    assert config.resolve_models_root(explicit) == explicit.resolve()

    monkeypatch.delenv("DIRECT3D_MODELS_DIR", raising=False)
    assert config.resolve_models_root() == (config.PROJECT_ROOT / "models").resolve()

    cfg_text = Path(config.__file__).read_text(encoding="utf-8")
    assert "/Users/" "vanch" not in cfg_text
    assert "/Volumes/" "1T" not in cfg_text
