"""Fused Metal patch-space SAT voxelizer replacing cudavoxelize.voxelize.

Avoids materializing the dense dim^3 boolean voxel buffer (3.375 GiB at 1536^3) by
dilating intersecting voxels directly into a uint32 atomic bitset in patch space
(885 KiB at 192^3 patches).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

_METAL_VOXEL_SRC = r"""
    int t = int(thread_position_in_grid.x);
    int num_tris = meta[0];
    if (t >= num_tris) return;
    int DIM = meta[1];
    int patch_size = meta[2];
    int grid = DIM / patch_size;

    int f0 = faces[t * 3 + 0];
    int f1 = faces[t * 3 + 1];
    int f2 = faces[t * 3 + 2];

    float3 v0 = float3(vertices[f0 * 3 + 0], vertices[f0 * 3 + 1], vertices[f0 * 3 + 2]);
    float3 v1 = float3(vertices[f1 * 3 + 0], vertices[f1 * 3 + 1], vertices[f1 * 3 + 2]);
    float3 v2 = float3(vertices[f2 * 3 + 0], vertices[f2 * 3 + 1], vertices[f2 * 3 + 2]);

    float3 bmin = min(v0, min(v1, v2));
    float3 bmax = max(v0, max(v1, v2));
    float dm1 = float(DIM - 1);
    float inv_dm1 = 1.0f / dm1;
    float half_vox = 0.5f * inv_dm1;

    // Exact SAT cannot intersect outside triangle AABB expanded by 1 voxel.
    int iMin = max(0, int(floor((bmin.x + 0.5f) * dm1)) - 1);
    int jMin = max(0, int(floor((bmin.y + 0.5f) * dm1)) - 1);
    int kMin = max(0, int(floor((bmin.z + 0.5f) * dm1)) - 1);
    int iMax = min(DIM - 1, int(floor((bmax.x + 0.5f) * dm1)) + 1);
    int jMax = min(DIM - 1, int(floor((bmax.y + 0.5f) * dm1)) + 1);
    int kMax = min(DIM - 1, int(floor((bmax.z + 0.5f) * dm1)) + 1);

    float3 e0 = v1 - v0;
    float3 e1 = v2 - v1;
    float3 e2 = v0 - v2;
    float3 axes[13] = {
        float3(1.0f, 0.0f, 0.0f),
        float3(0.0f, 1.0f, 0.0f),
        float3(0.0f, 0.0f, 1.0f),
        cross(e0, e1),
        float3(0.0f, -e0.z, e0.y),
        float3(0.0f, -e1.z, e1.y),
        float3(0.0f, -e2.z, e2.y),
        float3(e0.z, 0.0f, -e0.x),
        float3(e1.z, 0.0f, -e1.x),
        float3(e2.z, 0.0f, -e2.x),
        float3(-e0.y, e0.x, 0.0f),
        float3(-e1.y, e1.x, 0.0f),
        float3(-e2.y, e2.x, 0.0f),
    };
    float radii[13];
    for (int a = 0; a < 13; ++a) {
        float3 aa = abs(axes[a]);
        radii[a] = half_vox * (aa.x + aa.y + aa.z);
    }

    device atomic_uint* bits = (device atomic_uint*)patch_bitset;
    for (int i = iMin; i <= iMax; ++i) {
        float cx = float(i) * inv_dm1 - 0.5f + half_vox;
        for (int j = jMin; j <= jMax; ++j) {
            float cy = float(j) * inv_dm1 - 0.5f + half_vox;
            for (int k = kMin; k <= kMax; ++k) {
                float cz = float(k) * inv_dm1 - 0.5f + half_vox;
                float3 center = float3(cx, cy, cz);
                float3 t0 = v0 - center;
                float3 t1 = v1 - center;
                float3 t2 = v2 - center;
                bool hit = true;
                for (int a = 0; a < 13; ++a) {
                    float3 ax = axes[a];
                    if (ax.x == 0.0f && ax.y == 0.0f && ax.z == 0.0f) continue;
                    float p0 = dot(t0, ax);
                    float p1 = dot(t1, ax);
                    float p2 = dot(t2, ax);
                    float mn = min(p0, min(p1, p2));
                    float mxp = max(p0, max(p1, p2));
                    float r = radii[a];
                    if (mn > r || mxp < -r) {
                        hit = false;
                        break;
                    }
                }
                if (hit) {
                    int lx = i / patch_size;
                    int hx = min(i + 1, DIM - 1) / patch_size;
                    int ly = j / patch_size;
                    int hy = min(j + 1, DIM - 1) / patch_size;
                    int lz = k / patch_size;
                    int hz = min(k + 1, DIM - 1) / patch_size;
                    for (int px = lx; px <= hx; ++px) {
                        for (int py = ly; py <= hy; ++py) {
                            for (int pz = lz; pz <= hz; ++pz) {
                                uint pid = uint((px * grid + py) * grid + pz);
                                atomic_fetch_or_explicit(&bits[pid >> 5], (1u << (pid & 31u)), memory_order_relaxed);
                            }
                        }
                    }
                }
            }
        }
    }
"""


@lru_cache(maxsize=1)
def _get_voxel_kernel():
    return mx.fast.metal_kernel(
        name="fused_sat_patch_voxelize_v1",
        input_names=["vertices", "faces", "meta"],
        output_names=["patch_bitset"],
        source=_METAL_VOXEL_SRC,
        atomic_outputs=True,
    )


def voxelize_patches_metal(vertices: np.ndarray, faces: np.ndarray, dim: int, patch_size: int) -> np.ndarray:
    """Return sorted (N, 4) int32 patch coordinates [0, x, y, z] matching upstream voxelize."""
    verts = np.ascontiguousarray(vertices, dtype=np.float32) * np.float32(0.5)
    tris = np.ascontiguousarray(faces, dtype=np.int32)
    grid = dim // patch_size
    n_words = (grid**3 + 31) // 32
    meta = mx.array([len(tris), dim, patch_size], dtype=mx.int32)
    n_threads = ((len(tris) + 255) // 256) * 256
    kernel = _get_voxel_kernel()
    bitset = kernel(
        inputs=[mx.array(verts), mx.array(tris), meta],
        grid=(max(256, n_threads), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_words,)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )[0]
    mx.eval(bitset)
    words = np.array(bitset, dtype=np.uint32)
    # Unpack set bits into flat patch indices in ascending order.
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")[: grid**3]
    flat = np.flatnonzero(bits)
    x = flat // (grid * grid)
    y = (flat // grid) % grid
    z = flat % grid
    out = np.zeros((len(flat), 4), dtype=np.int32)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = z
    return out


def mesh_patches_mlx(vertices: np.ndarray, faces: np.ndarray, resolution: int, patch_size: int, max_tokens: int) -> np.ndarray:
    """1:1 port of upstream direct3d.utils.voxelization.mesh_patches using fused Metal kernel."""
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    extent = float((high - low).max())
    if extent <= 0:
        raise ValueError("The coarse mesh has zero extent.")
    centered = ((vertices - (low + high) * 0.5) * (1.9 / extent)).astype(np.float32)
    scale = 1.0
    while True:
        coords = voxelize_patches_metal(centered * np.float32(scale), faces, dim=resolution, patch_size=patch_size)
        if len(coords) == 0:
            raise ValueError(f"No occupied patches at resolution {resolution}.")
        if len(coords) <= max_tokens:
            return coords
        if scale < 1.0 / (resolution - 1):
            raise ValueError(f"At resolution {resolution} the mesh needs at least {len(coords)} tokens.")
        scale *= 0.99
