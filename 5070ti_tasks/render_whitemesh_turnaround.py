"""Blender Headless White-Mesh (Clay) Inspection Sheet Renderer.

Imports a generated .glb / .obj white mesh, normalizes height/centering,
applies a crisp neutral clay shader + 3-point studio lighting, and renders
5 inspection views (Front, 3/4 Hero, Side, Back, Face Close-Up) stitched into
a single review PNG so you can immediately check likeness & sculpt quality.

Usage on the 5070 Ti machine (Blender 4.x):
  blender --background --python 5070ti_tasks/render_whitemesh_turnaround.py -- \
      --mesh outputs/whitemesh/gpt_adult_whitemesh.glb \
      --out outputs/whitemesh/gpt_adult_clay_review.png \
      --target-height 1.68
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True, help="Path to .glb or .obj white mesh")
    parser.add_argument("--out", required=True, help="Output PNG path for stitched review sheet")
    parser.add_argument("--target-height", type=float, default=1.65, help="Normalized height in meters (1.68 GPT / 1.15 DeepSeek)")
    parser.add_argument("--samples", type=int, default=48, help="Cycles render samples per view")
    parser.add_argument("--res", type=int, default=768, help="Per-view vertical resolution")
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_and_normalize_mesh(mesh_path: Path, target_height: float):
    ext = mesh_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(mesh_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(mesh_path))
    else:
        raise ValueError(f"Unsupported mesh format: {ext}")

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {mesh_path}")

    # Apply clay material + smooth shading
    clay_mat = bpy.data.materials.new(name="NeutralClay")
    clay_mat.use_nodes = True
    bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.76, 0.77, 0.79, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.48
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.35

    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(clay_mat)
        for poly in obj.data.polygons:
            poly.use_smooth = True

    # Create parent empty to normalize scale & place feet at Z=0
    bpy.context.view_layer.update()
    min_co = Vector((1e9, 1e9, 1e9))
    max_co = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            w_co = obj.matrix_world @ Vector(corner)
            min_co.x = min(min_co.x, w_co.x)
            min_co.y = min(min_co.y, w_co.y)
            min_co.z = min(min_co.z, w_co.z)
            max_co.x = max(max_co.x, w_co.x)
            max_co.y = max(max_co.y, w_co.y)
            max_co.z = max(max_co.z, w_co.z)

    cur_h = max(1e-4, max_co.z - min_co.z)
    scale = target_height / cur_h
    center_xy = Vector(((min_co.x + max_co.x) * 0.5, (min_co.y + max_co.y) * 0.5, min_co.z))

    root = bpy.data.objects.new("CharacterRoot", None)
    bpy.context.scene.collection.objects.link(root)
    for obj in meshes:
        obj.parent = root
    root.scale = (scale, scale, scale)
    root.location = (-center_xy.x * scale, -center_xy.y * scale, -center_xy.z * scale)
    bpy.context.view_layer.update()
    return root


def setup_studio(target_height: float, samples: int, res: int):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    # Enable GPU if available (OPTIX/CUDA on 5070 Ti)
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = True
        scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = int(res * 0.72)
    scene.render.resolution_y = res
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"

    # Neutral dark-gray studio background
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.06, 0.07, 0.09, 1.0)
        bg.inputs["Strength"].default_value = 0.7

    # 3-Point studio lighting (Key, Fill, Rim)
    lights = [
        ("KeyLight", "AREA", (2.4, -2.6, target_height * 1.4), (55, 0, 42), 260, 2.2),
        ("FillLight", "AREA", (-2.6, -1.8, target_height * 0.9), (70, 0, -55), 110, 3.0),
        ("RimLight", "AREA", (0.2, 2.8, target_height * 1.5), (125, 0, 180), 220, 2.0),
    ]
    for name, ltype, loc, rot_deg, energy, size in lights:
        ldata = bpy.data.lights.new(name=name, type=ltype)
        ldata.energy = energy
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lobj)

    # Camera
    cam_data = bpy.data.cameras.new("ReviewCam")
    cam_data.lens = 75.0
    cam_obj = bpy.data.objects.new("ReviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def aim_camera(cam_obj, loc, target):
    cam_obj.location = Vector(loc)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def stitch_views(panel_paths, out_path: Path):
    """Stitch rendered view PNGs side-by-side (uses Pillow if available, else Blender Image API)."""
    try:
        from PIL import Image  # type: ignore

        imgs = [Image.open(p) for p in panel_paths]
        w = sum(im.width for im in imgs)
        h = max(im.height for im in imgs)
        canvas = Image.new("RGB", (w, h), (15, 18, 24))
        x = 0
        for im in imgs:
            canvas.paste(im, (x, 0))
            x += im.width
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(str(out_path))
    except Exception:
        # Fallback: copy front view and keep individual panels in same folder
        import shutil

        shutil.copy2(panel_paths[0], out_path)


def main():
    args = parse_args()
    mesh_path = Path(args.mesh).resolve()
    out_path = Path(args.out).resolve()
    tmp_dir = out_path.parent / f"{out_path.stem}_panels"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    import_and_normalize_mesh(mesh_path, args.target_height)
    cam = setup_studio(args.target_height, args.samples, args.res)

    h = args.target_height
    dist = h * 2.25
    mid_z = h * 0.50
    head_z = h * 0.84

    views = [
        ("01_front", (0.0, -dist, mid_z), (0.0, 0.0, mid_z)),
        ("02_hero34", (dist * 0.58, -dist * 0.81, mid_z * 1.05), (0.0, 0.0, mid_z)),
        ("03_side", (dist, 0.0, mid_z), (0.0, 0.0, mid_z)),
        ("04_back", (0.0, dist, mid_z), (0.0, 0.0, mid_z)),
        ("05_face_closeup", (0.12, -h * 0.72, head_z), (0.0, 0.0, head_z)),
    ]

    panel_paths = []
    for name, loc, tgt in views:
        aim_camera(cam, loc, tgt)
        p = tmp_dir / f"{name}.png"
        bpy.context.scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        panel_paths.append(p)

    stitch_views(panel_paths, out_path)
    print(f"Saved clay inspection sheet: {out_path}")
    print(f"Individual panels saved in: {tmp_dir}")


if __name__ == "__main__":
    main()
