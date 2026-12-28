#!/usr/bin/env python3
"""Headless Blender 1080p multi-angle + wireframe/voxel/albedo wipe renderer.

Usage:
  blender --background --python scripts/render_showcase.py -- \
    --glb /path/to/textured.glb \
    --clay-glb /path/to/shape_1024.glb \
    --voxel-ply /path/to/voxels_albedo_1024.ply \
    --out-dir /path/to/renders
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def normalize_collection(objs):
    bbox_min = Vector((1e9, 1e9, 1e9))
    bbox_max = Vector((-1e9, -1e9, -1e9))
    for obj in objs:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            bbox_min.x = min(bbox_min.x, wc.x)
            bbox_min.y = min(bbox_min.y, wc.y)
            bbox_min.z = min(bbox_min.z, wc.z)
            bbox_max.x = max(bbox_max.x, wc.x)
            bbox_max.y = max(bbox_max.y, wc.y)
            bbox_max.z = max(bbox_max.z, wc.z)
    center = (bbox_min + bbox_max) * 0.5
    extent = max(bbox_max.x - bbox_min.x, bbox_max.y - bbox_min.y, bbox_max.z - bbox_min.z, 1e-5)
    scale = 2.0 / extent
    for obj in objs:
        obj.location = (obj.location - center) * scale
        obj.scale = obj.scale * scale


def setup_studio(res_x=1920, res_y=1080, samples=32):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "CYCLES"
    if scene.render.engine == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"

    # Dark studio backdrop (avoid flat gray turntable).
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.045, 0.052, 0.068, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    # Three-point lighting rig.
    def add_area(name, loc, target, energy, size, color):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    add_area("Key", (3.2, -3.5, 3.0), (0, 0, 0), 340.0, 2.8, (1.0, 0.97, 0.92))
    add_area("Fill", (-3.5, -2.0, 1.8), (0, 0, 0), 150.0, 3.2, (0.76, 0.86, 1.0))
    add_area("Rim", (0.2, 3.6, 2.6), (0, 0, 0), 210.0, 2.6, (0.90, 0.95, 1.0))

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 45.0
    cam = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam


def aim_camera(cam, angle_deg, elev_deg=12.0, dist=4.6):
    az = math.radians(angle_deg)
    el = math.radians(elev_deg)
    loc = Vector((dist * math.cos(el) * math.sin(az), -dist * math.cos(el) * math.cos(az), dist * math.sin(el)))
    cam.location = loc
    direction = Vector((0, 0, 0)) - loc
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def import_mesh(path: Path):
    before = set(bpy.data.objects)
    suf = path.suffix.lower()
    if suf in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suf == ".ply":
        bpy.ops.wm.ply_import(filepath=str(path))
    elif suf == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        raise ValueError(f"Unsupported mesh format: {path}")
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    normalize_collection(added)
    return added


def make_clay_mat():
    mat = bpy.data.materials.new("Clay")
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.76, 0.77, 0.80, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    return mat


def make_dark_base_mat():
    mat = bpy.data.materials.new("DarkBase")
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.06, 0.08, 0.11, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    return mat


def make_wire_mat():
    mat = bpy.data.materials.new("Wire")
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.14, 0.88, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Emission Color"].default_value = (0.10, 0.72, 0.96, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 1.15
    return mat


def make_vertex_color_mat(has_vcol=True):
    mat = bpy.data.materials.new("VCol")
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if has_vcol:
        attr = nt.nodes.new("ShaderNodeVertexColor")
        attr.layer_name = "Col"
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.6
    else:
        bsdf.inputs["Base Color"].default_value = (0.18, 0.72, 0.92, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.35
        bsdf.inputs["Metallic"].default_value = 0.25
    return mat


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--glb", type=Path, required=True)
    p.add_argument("--clay-glb", type=Path, default=None)
    p.add_argument("--voxel-ply", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--res", nargs=2, type=int, default=[1280, 720])
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    angles = [("front", 0), ("three_quarter", 38), ("side", 90), ("back", 180)]

    # 1) Textured / main GLB multi-angle.
    clear_scene()
    scene, cam = setup_studio(args.res[0], args.res[1])
    import_mesh(args.glb)
    for label, deg in angles:
        aim_camera(cam, deg, elev_deg=9.0, dist=5.5)
        scene.render.filepath = str(args.out_dir / f"albedo_{label}.png")
        bpy.ops.render.render(write_still=True)

    # 2) Clay + crisp decimated Wireframe overlay layers (front + three_quarter) for wipe comparisons.
    clay_src = args.clay_glb or args.glb
    clear_scene()
    scene, cam = setup_studio(args.res[0], args.res[1])
    objs = import_mesh(clay_src)
    clay_mat = make_clay_mat()
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(clay_mat)
    for label, deg in (("front", 0), ("three_quarter", 38), ("back", 180)):
        aim_camera(cam, deg, elev_deg=9.0, dist=5.5)
        scene.render.filepath = str(args.out_dir / f"clay_{label}.png")
        bpy.ops.render.render(write_still=True)

    dark_mat = make_dark_base_mat()
    wire_mat = make_wire_mat()
    for o in objs:
        n_polys = len(o.data.polygons)
        if n_polys > 35000:
            dec = o.modifiers.new("Dec", "DECIMATE")
            dec.ratio = 35000.0 / float(n_polys)
        o.data.materials.clear()
        o.data.materials.append(dark_mat)
        o.data.materials.append(wire_mat)
        mod = o.modifiers.new("Wire", "WIREFRAME")
        mod.thickness = 0.0018
        mod.use_even_offset = False
        mod.use_replace = False
        mod.material_offset = 1
    for label, deg in (("front", 0), ("three_quarter", 38)):
        aim_camera(cam, deg, elev_deg=9.0, dist=5.5)
        scene.render.filepath = str(args.out_dir / f"wireframe_{label}.png")
        bpy.ops.render.render(write_still=True)

    # 3) Optional sparse voxel cubes PLY.
    if args.voxel_ply and args.voxel_ply.is_file():
        clear_scene()
        scene, cam = setup_studio(args.res[0], args.res[1])
        vobjs = import_mesh(args.voxel_ply)
        for o in vobjs:
            # Align raw Y-up PLY voxel coordinates with glTF-imported Z-up meshes.
            o.rotation_euler[0] += math.pi / 2.0
            has_vc = bool(o.data.color_attributes)
            vc_mat = make_vertex_color_mat(has_vcol=has_vc)
            if has_vc:
                vc_mat.node_tree.nodes["Color Attribute"].layer_name = o.data.color_attributes[0].name
            o.data.materials.clear()
            o.data.materials.append(vc_mat)
        bpy.context.view_layer.update()
        normalize_collection(vobjs)
        for label, deg in (("front", 0), ("three_quarter", 38)):
            aim_camera(cam, deg, elev_deg=9.0, dist=5.5)
            scene.render.filepath = str(args.out_dir / f"voxel_{label}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
