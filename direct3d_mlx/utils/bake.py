"""UV parameterization (xatlas), native C++20 rasterization, island padding, and GLB baking."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..kernels.native_ops import uv_rasterize_native
from .surface import SurfaceCPU


@dataclass
class Atlas:
    vertex_ids: np.ndarray
    faces: np.ndarray
    uv: np.ndarray

    def __post_init__(self):
        self.uv[:, 1] = 1.0 - (1.0 - self.uv[:, 1])


def existing_atlas(mesh: trimesh.Trimesh) -> Atlas | None:
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or uv.shape != (len(mesh.vertices), 2):
        return None
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        return None
    tris = uv[mesh.faces]
    a, b = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    collapsed = a[:, 0] * b[:, 1] == a[:, 1] * b[:, 0]
    if collapsed.any() and (mesh.area_faces[collapsed] > 0).any():
        return None
    return Atlas(np.arange(len(uv)), np.asarray(mesh.faces, dtype=np.int32), np.array(uv, dtype=np.float32))


def _adjacency(faces: np.ndarray, vertex_count: int):
    edges = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    return coo_matrix((np.ones(faces.size, dtype=np.float32), edges), shape=(vertex_count, vertex_count)).tocsr()


def _unwrap_proxy(xyz: np.ndarray, faces: np.ndarray) -> np.ndarray:
    graph = _adjacency(faces, len(xyz))
    degree = np.maximum(graph.sum(axis=1).A, 1.0)
    for _ in range(3):
        xyz = 0.5 * (xyz + graph @ xyz / degree)
    return xyz * 128.0


def _partitions(centers: np.ndarray, ids: np.ndarray):
    if len(ids) <= 16384:
        yield ids
        return
    pts = centers[ids]
    axis = np.ptp(pts, axis=0).argmax()
    mid = len(ids) // 2
    ordered = ids[pts[:, axis].argpartition(mid)]
    yield from _partitions(centers, ordered[:mid])
    yield from _partitions(centers, ordered[mid:])


def unwrap(xyz: np.ndarray, faces: np.ndarray, size: int) -> Atlas:
    import xatlas

    atlas = xatlas.Atlas()
    centers = xyz[faces].mean(axis=1)
    parts = []
    for ids in _partitions(centers, np.arange(len(faces))):
        verts, local = np.unique(faces[ids].reshape(-1), return_inverse=True)
        atlas.add_mesh(xyz[verts], local.reshape(-1, 3).astype(np.uint32))
        parts.append((ids, verts))
    pack = xatlas.PackOptions()
    pack.resolution, pack.padding = size, 2
    charts = xatlas.ChartOptions()
    charts.max_cost, charts.normal_deviation_weight = 4.0, 1.5
    atlas.generate(chart_options=charts, pack_options=pack)

    out_faces = np.empty(faces.shape, dtype=np.int32)
    mapping, uvs, off = [], [], 0
    for i, (ids, verts) in enumerate(parts):
        src, idxs, uv = atlas[i]
        mapping.append(verts[src])
        uvs.append(uv)
        out_faces[ids] = idxs + off
        off += len(src)
    res = Atlas(np.concatenate(mapping), out_faces, np.concatenate(uvs).astype(np.float32))
    if not np.array_equal(res.vertex_ids[out_faces], faces):
        raise RuntimeError("UV unwrap changed input triangles")
    if not np.isfinite(res.uv).all():
        raise RuntimeError("UV unwrap produced non-finite coordinates")
    return res


def _invalid_faces(atlas: Atlas, rast: np.ndarray, conflicts: np.ndarray) -> np.ndarray:
    faces, uv = atlas.faces, atlas.uv
    count, labels = connected_components(_adjacency(faces, len(uv)), directed=False)
    islands = labels[faces[:, 0]]
    visible = np.zeros(len(faces) + 1, dtype=bool)
    visible[rast[..., 3].astype(np.int32)] = True
    covered = np.zeros(count, dtype=bool)
    covered[islands[visible[1:]]] = True
    a, b, c = uv[faces].astype(np.float64).transpose(1, 0, 2)
    b -= a
    c -= a
    bad = ~covered[islands] | (b[:, 0] * c[:, 1] == b[:, 1] * c[:, 0])
    if len(conflicts):
        bad[conflicts] = True
    return bad


def _free_blocks(atlas: Atlas, bad: np.ndarray, size: int):
    xy = atlas.uv * (size, -size) + (0, size)
    tris = xy[atlas.faces[~bad]]
    x0, y0 = np.floor(tris.min(axis=1) - 1).astype(np.int32).clip(0, size).T
    x1, y1 = np.ceil(tris.max(axis=1) + 1).astype(np.int32).clip(0, size).T
    bounds = np.zeros((size + 1, size + 1), dtype=np.int32)
    for x, y, d in ((x0, y0, 1), (x1, y0, -1), (x1, y1, 1), (x0, y1, -1)):
        np.add.at(bounds, (y, x), d)
    bounds.cumsum(axis=0, out=bounds)
    bounds.cumsum(axis=1, out=bounds)
    free = (bounds[:size, :size] == 0).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 3)
    count = int(bad.sum())
    for width in (4, 2):
        valid = cv2.erode(free, np.ones((width, width), np.uint8), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        grid = slice(width, size - 2 * width + 1, width)
        y, x = np.nonzero(valid[grid, grid])
        x, y = (x + 1) * width, (y + 1) * width
        if len(x) < count and width == 4:
            blocks = []
            for row in range(2, size - width - 1):
                for col in np.flatnonzero(valid[row, 2 : size - width - 1]) + 2:
                    if valid[row, col]:
                        valid[row : row + width, max(0, col - width + 1) : col + width] = 0
                        blocks.append((col, row))
            if len(blocks) >= count:
                x, y = np.asarray(blocks).T
        if len(x) >= count:
            order = np.argsort(-dist[y + width // 2, x + width // 2], kind="stable")[:count]
            return np.column_stack((x[order], y[order])), width
    raise ValueError("Insufficient free UV space for texture repair.")


def _move_faces(atlas: Atlas, ids: np.ndarray, xy: np.ndarray, width: int, size: int) -> Atlas:
    lo, hi = (1.41, 2.59) if width == 4 else (0.495, 1.495)
    corners = (xy[:, None] + np.array([[lo, lo], [hi, lo], [lo, hi]])) / size
    corners[..., 1] = 1.0 - corners[..., 1]
    faces = atlas.faces.copy()
    faces[ids] = len(atlas.uv) + np.arange(3 * len(ids)).reshape(-1, 3)
    vertex_ids = np.concatenate((atlas.vertex_ids, atlas.vertex_ids[atlas.faces[ids]].ravel()))
    uv = np.vstack((atlas.uv, corners.reshape(-1, 2).astype(np.float32)))
    used, idxs = np.unique(faces.ravel(), return_inverse=True)
    return Atlas(vertex_ids[used], idxs.astype(np.int32).reshape(-1, 3), uv[used])


def _prepare_atlas(surface: SurfaceCPU, size: int):
    mesh = surface.mesh
    atlas = existing_atlas(mesh)
    if atlas is not None:
        rast, conflicts = uv_rasterize_native(atlas.uv, atlas.faces, size)
        if len(conflicts):
            atlas = None
    if atlas is None:
        print(f"Unwrapping {len(mesh.faces):,} triangles with xatlas", flush=True)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        atlas = unwrap(_unwrap_proxy(surface.xyz, faces), faces, size)
        rast, conflicts = uv_rasterize_native(atlas.uv, atlas.faces, size)
    bad = _invalid_faces(atlas, rast, conflicts)
    if not bad.any():
        return atlas, rast, None
    for _ in range(10):
        ids = np.flatnonzero(bad)
        xy, width = _free_blocks(atlas, bad, size)
        repaired = _move_faces(atlas, ids, xy, width, size)
        rast, conflicts = uv_rasterize_native(repaired.uv, repaired.faces, size)
        extra = _invalid_faces(repaired, rast, conflicts)
        if not extra.any():
            return repaired, rast, (ids, xy, width)
        if (extra & bad).any():
            break
        bad |= extra
    raise RuntimeError("Could not assign non-overlapping texels to all UV islands.")


def pad_islands(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        raise ValueError("UV atlas covers no colored texels")
    if valid.all():
        return rgb
    _, nearest = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.empty((int(valid.sum()) + 1, rgb.shape[-1]), dtype=np.uint8)
    palette[nearest[valid]] = rgb[valid]
    return palette[nearest]


def _sample(surface: SurfaceCPU, colors: np.ndarray, faces: np.ndarray, bary: np.ndarray, *, corner: bool = False) -> np.ndarray:
    rgb, hit = surface.interpolate(colors, faces, bary)
    if corner and not hit.all():
        centers = np.full_like(bary[~hit], 1.0 / 3.0)
        rgb[~hit], hit[~hit] = surface.interpolate(colors, faces[~hit], centers)
    if not hit.all():
        pts = (surface.tri[faces[~hit]] * bary[~hit, :, None]).sum(axis=1)
        grid = pts * float(surface.resolution) - 0.5
        coords = surface.coords.astype(np.float32)
        from scipy.spatial import cKDTree

        tree = cKDTree(coords)
        _, nn_idx = tree.query(grid, k=1)
        rgb[~hit] = colors[nn_idx]
    return rgb


def _paint_blocks(pixels: np.ndarray, surface: SurfaceCPU, colors: np.ndarray, ids: np.ndarray, xy: np.ndarray, width: int) -> None:
    corners = [_sample(surface, colors, ids, np.broadcast_to(b, (len(ids), 3)).copy(), corner=True) for b in np.eye(3, dtype=np.float32)]
    a, b, c = corners
    block = np.stack((a, b, c, b + c - a), axis=1).reshape(-1, 2, 2, 3)
    block = np.round(np.clip(block, 0.0, 1.0) * 255.0).astype(np.uint8)
    x, y = xy.T
    for j in range(width):
        for i in range(width):
            pixels[y + j, x + i] = block[:, j * 2 // width, i * 2 // width]


def bake_texture_cpu(surface: SurfaceCPU, colors: np.ndarray, size: int = 2048) -> trimesh.Trimesh:
    if colors.shape != (len(surface.coords), 3):
        raise ValueError("Expected one RGB color per occupied surface voxel.")
    mesh = surface.mesh
    atlas, rast, patches = _prepare_atlas(surface, size)
    rf = rast.reshape(-1, 4)
    texels = np.zeros((size * size, 3), dtype=np.uint8)
    valid = rf[:, 3] > 0
    vis = np.flatnonzero(valid)
    for st in range(0, len(vis), 65536):
        px = vis[st : st + 65536]
        samp = rf[px]
        faces = samp[:, 3].astype(np.int64) - 1
        bary = np.concatenate([samp[:, :2], 1.0 - samp[:, :2].sum(axis=1, keepdims=True)], axis=1).astype(np.float32)
        vals = _sample(surface, colors, faces, bary)
        texels[px] = np.round(np.clip(vals, 0.0, 1.0) * 255.0).astype(np.uint8)

    pixels = pad_islands(texels.reshape(size, size, 3), valid.reshape(size, size))
    if patches is not None:
        _paint_blocks(pixels, surface, colors, *patches)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(pixels),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    return trimesh.Trimesh(
        vertices=mesh.vertices[atlas.vertex_ids],
        faces=atlas.faces,
        vertex_normals=mesh.vertex_normals[atlas.vertex_ids],
        visual=trimesh.visual.texture.TextureVisuals(uv=atlas.uv, material=material),
        process=False,
    )
