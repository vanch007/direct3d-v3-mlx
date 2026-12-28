"""ctypes wrappers around compiled macOS C++20 native extensions."""

from __future__ import annotations

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import NATIVE_BUILD_DIR

_NATIVE_DIR = NATIVE_BUILD_DIR.parent


class _FillHolesResult(ctypes.Structure):
    _fields_ = [
        ("tris", ctypes.POINTER(ctypes.c_int32)),
        ("num_tris", ctypes.c_int64),
        ("kept_loops", ctypes.c_int32),
        ("total_loops", ctypes.c_int32),
    ]


def ensure_built() -> None:
    expected = [
        NATIVE_BUILD_DIR / "libfill_holes.dylib",
        NATIVE_BUILD_DIR / "libsurface_cover.dylib",
        NATIVE_BUILD_DIR / "libuv_raster.dylib",
    ]
    if all(p.is_file() for p in expected):
        return
    subprocess.run(["make", "-C", str(_NATIVE_DIR)], check=True)


@lru_cache(maxsize=1)
def _load_fill_holes():
    ensure_built()
    lib = ctypes.CDLL(str(NATIVE_BUILD_DIR / "libfill_holes.dylib"))
    lib.fill_holes_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_double,
    ]
    lib.fill_holes_cpu.restype = _FillHolesResult
    lib.fill_holes_free.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    lib.fill_holes_free.restype = None
    return lib


@lru_cache(maxsize=1)
def _load_surface_cover():
    ensure_built()
    lib = ctypes.CDLL(str(NATIVE_BUILD_DIR / "libsurface_cover.dylib"))
    lib.surface_cover_triangle_bits.argtypes = []
    lib.surface_cover_triangle_bits.restype = ctypes.c_int32
    lib.surface_cover_count.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.surface_cover_count.restype = ctypes.c_int32
    lib.surface_cover_emit.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.surface_cover_emit.restype = ctypes.c_int32
    return lib


@lru_cache(maxsize=1)
def _load_uv_raster():
    ensure_built()
    lib = ctypes.CDLL(str(NATIVE_BUILD_DIR / "libuv_raster.dylib"))
    lib.uv_rasterize_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
    ]
    lib.uv_rasterize_cpu.restype = ctypes.c_int64
    lib.uv_rasterize_free.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    lib.uv_rasterize_free.restype = None
    return lib


def fill_holes_native(
    vertices: np.ndarray,
    boundary_edges: np.ndarray,
    unique_edges: np.ndarray,
    max_edge_length: float = float("inf"),
) -> np.ndarray:
    if len(boundary_edges) == 0:
        return np.empty((0, 3), dtype=np.int32)
    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    bedges = np.ascontiguousarray(boundary_edges, dtype=np.int32)
    uedges = np.ascontiguousarray(unique_edges, dtype=np.int32)
    lib = _load_fill_holes()
    res = lib.fill_holes_cpu(
        verts.ctypes.data,
        len(verts),
        bedges.ctypes.data,
        len(bedges),
        uedges.ctypes.data,
        len(uedges),
        float(max_edge_length),
    )
    if np.isfinite(max_edge_length) and res.total_loops > 0:
        print(
            f"Hole filling at max edge {max_edge_length}: kept {res.kept_loops}/{res.total_loops} complete loops",
            flush=True,
        )
    if res.num_tris <= 0 or not res.tris:
        return np.empty((0, 3), dtype=np.int32)
    try:
        arr = np.ctypeslib.as_array(res.tris, shape=(res.num_tris, 3)).copy()
    finally:
        lib.fill_holes_free(res.tris)
    return arr


def surface_cover_triangle_bits() -> int:
    return int(_load_surface_cover().surface_cover_triangle_bits())


def surface_cover_native(
    triangles: np.ndarray,
    resolution: int,
    offsets: np.ndarray | None = None,
    total: int = -1,
) -> np.ndarray:
    tri = np.ascontiguousarray(triangles, dtype=np.float32)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3):
        raise ValueError(f"Expected (F, 3, 3) float32 triangles, got {tri.shape}")
    lib = _load_surface_cover()
    num_tris = len(tri)
    if total < 0:
        counts = np.empty((num_tris,), dtype=np.int64)
        rc = lib.surface_cover_count(tri.ctypes.data, num_tris, int(resolution), counts.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"surface_cover_count failed with code {rc}")
        return counts
    assert offsets is not None
    off = np.ascontiguousarray(offsets, dtype=np.int64)
    if len(off) != num_tris:
        raise ValueError("offsets length must match triangle count")
    pairs = np.empty((total,), dtype=np.int64)
    rc = lib.surface_cover_emit(tri.ctypes.data, num_tris, int(resolution), off.ctypes.data, pairs.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"surface_cover_emit failed with code {rc}")
    return pairs


def uv_rasterize_native(uv: np.ndarray, faces: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    uv_arr = np.ascontiguousarray(uv, dtype=np.float32)
    f_arr = np.ascontiguousarray(faces, dtype=np.int32)
    rast = np.empty((size, size, 4), dtype=np.float32)
    conflicts_ptr = ctypes.POINTER(ctypes.c_int32)()
    lib = _load_uv_raster()
    n_conf = lib.uv_rasterize_cpu(
        uv_arr.ctypes.data,
        len(uv_arr),
        f_arr.ctypes.data,
        len(f_arr),
        int(size),
        rast.ctypes.data,
        ctypes.byref(conflicts_ptr),
    )
    if n_conf < 0:
        raise RuntimeError(f"uv_rasterize_cpu failed with code {n_conf}")
    if n_conf > 0 and conflicts_ptr:
        try:
            conflicts = np.ctypeslib.as_array(conflicts_ptr, shape=(n_conf,)).copy()
        finally:
            lib.uv_rasterize_free(conflicts_ptr)
    else:
        conflicts = np.empty((0,), dtype=np.int32)
    return rast, conflicts
