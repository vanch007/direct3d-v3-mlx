"""Mesh loading, pyfqmr decimation, and voxel-proxy PLY/GLB export for showcase wipes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def load_coarse(source: trimesh.Trimesh | str | Path) -> trimesh.Trimesh:
    if isinstance(source, trimesh.Trimesh):
        mesh = source
    else:
        path = Path(source)
        if path.suffix.lower() not in (".obj", ".glb", ".ply"):
            raise ValueError("Choose a coarse mesh in OBJ, GLB, or PLY format.")
        mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not len(mesh.vertices):
        raise ValueError("The coarse mesh must contain triangles.")
    if not np.isfinite(mesh.vertices).all() or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("The coarse mesh contains invalid vertices or face indices.")
    return mesh


def export_mesh(vertices: np.ndarray, faces: np.ndarray, target_faces: int | None) -> trimesh.Trimesh:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if target_faces is not None and len(f) > target_faces:
        import pyfqmr

        simp = pyfqmr.Simplify()
        simp.setMesh(v, f)
        simp.simplify_mesh(target_count=int(target_faces), aggressiveness=5, preserve_border=True, verbose=False)
        v, f, _ = simp.getMesh()
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def export_voxel_cubes_ply(coords_xyz: np.ndarray, resolution: int, out_path: Path, *, max_cubes: int = 40000, colors: np.ndarray | None = None) -> None:
    """Export sparse voxel centers as a lightweight cube mesh PLY for wireframe->voxel->albedo wipes."""
    n = len(coords_xyz)
    if n == 0:
        return
    if n > max_cubes:
        rng = np.random.default_rng(42)
        sel = rng.choice(n, size=max_cubes, replace=False)
        coords_xyz = coords_xyz[sel]
        if colors is not None:
            colors = colors[sel]
    centers = (coords_xyz.astype(np.float32) + 0.5) / float(resolution) - 0.5
    hs = 0.5 / float(resolution) * max(1.0, (n / max(1, len(coords_xyz))) ** (1.0 / 3.0) * 0.9)
    # Unit cube offsets (8 verts, 12 tris).
    cube_v = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=np.float32,
    ) * hs
    cube_f = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]],
        dtype=np.int32,
    )
    m = len(centers)
    verts = (centers[:, None, :] + cube_v[None, :, :]).reshape(-1, 3)
    faces = (cube_f[None, :, :] + (np.arange(m, dtype=np.int32) * 8)[:, None, None]).reshape(-1, 3)
    kwargs = {}
    if colors is not None:
        vc = np.repeat(np.clip(colors * 255.0, 0, 255).astype(np.uint8), 8, axis=0)
        kwargs["vertex_colors"] = vc
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False, **kwargs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path)
