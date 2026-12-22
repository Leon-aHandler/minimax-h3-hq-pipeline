"""Headless Blender 4.5 LTS 3D whitebox & depth previs worker.

Invoked by blender_previs.py:
    blender --background --factory-startup --python blender_previs_worker.py -- \
        --spec scene.json --out-dir previs_out [--engine cycles_cpu] [--samples 20]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_previs import guide_indices, read_scene, selected_shots, shot_keyframes


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--engine", choices=("cycles_cpu", "cycles_gpu", "eevee"), default="cycles_cpu")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--save-blend", action="store_true", default=True)
    return parser.parse_args(argv)


def hex_to_rgba(color, alpha: float = 1.0) -> tuple[float, float, float, float]:
    if isinstance(color, (list, tuple)) and len(color) >= 3:
        vals = [float(c) for c in color[:3]]
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        return (vals[0], vals[1], vals[2], float(color[3]) if len(color) > 3 else alpha)
    s = str(color).lstrip("#")
    r, g, b = int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0
    # sRGB to linear approximation for Cycles/EEVEE Principled BSDF
    return (r ** 2.2, g ** 2.2, b ** 2.2, alpha)


def make_material(name: str, color, roughness: float = 0.72, metallic: float = 0.0, emission: float = 0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    rgba = hex_to_rgba(color)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def add_box(name: str, loc, size, mat, rot_deg=(0, 0, 0), parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size[0], size[1], size[2])
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_cyl(name: str, loc, radius: float, depth: float, mat, rot_deg=(0, 0, 0), parent=None, verts: int = 24):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    if parent is not None:
        obj.parent = parent
    return obj


def add_sphere(name: str, loc, radius, mat, parent=None, segs: int = 20):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=14, radius=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    if isinstance(radius, (list, tuple)):
        obj.scale = tuple(radius)
    else:
        obj.scale = (radius, radius, radius)
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    if parent is not None:
        obj.parent = parent
    return obj


def add_limb(name: str, p0: Vector, p1: Vector, radius: float, mat, parent):
    vec = p1 - p0
    length = vec.length
    if length < 1e-4:
        return None
    mid = (p0 + p1) * 0.5
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=radius, depth=length, location=mid)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = vec.normalized().to_track_quat("Z", "Y")
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    obj.parent = parent
    return obj


def build_set_piece(item: dict, idx: int):
    kind = item.get("type", "box")
    name = item.get("name", f"set_{idx}_{kind}")
    loc = Vector(item.get("location", [0, 0, 0]))
    rot = tuple(item.get("rotation_deg", [0, 0, 0]))
    color = item.get("color", "#4a5360")
    mat = make_material(
        f"Mat_{name}", color,
        roughness=float(item.get("roughness", 0.78)),
        metallic=float(item.get("metallic", 0.0)),
        emission=float(item.get("emission", 0.0)),
    )

    if kind == "box":
        size = item.get("size", [1, 1, 1])
        return add_box(name, loc, size, mat, rot_deg=rot)
    if kind == "cylinder":
        return add_cyl(name, loc, float(item.get("radius", 0.3)), float(item.get("height", 1.0)), mat, rot_deg=rot)
    if kind == "doorway":
        # Wall along local X with recessed doorway, hinged door leaf, handle, and optional side window
        root = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(root)
        root.location = loc
        root.rotation_euler = Euler([math.radians(a) for a in rot], "XYZ")

        wall_w = float(item.get("wall_width", 4.5))
        wall_h = float(item.get("wall_height", 2.9))
        wall_t = float(item.get("wall_thickness", 0.20))
        door_w = float(item.get("door_width", 0.92))
        door_h = float(item.get("door_height", 2.12))
        open_deg = float(item.get("door_open_deg", 28.0))
        win_w = float(item.get("side_window_width", 0.42))

        wall_mat = mat
        wood_mat = make_material(f"Mat_{name}_wood", item.get("door_color", "#3b2316"), roughness=0.55)
        metal_mat = make_material(f"Mat_{name}_metal", "#b5a68a", roughness=0.32, metallic=0.85)
        glass_mat = make_material(f"Mat_{name}_glass", item.get("window_color", "#6e9cb8"), roughness=0.2, emission=float(item.get("window_emission", 0.65)))

        # Opening spans [-door_w/2 - win_w, +door_w/2]
        open_left = -door_w * 0.5 - win_w
        open_right = door_w * 0.5
        left_w = max(0.2, wall_w * 0.5 + open_left)
        right_w = max(0.2, wall_w * 0.5 - open_right)
        top_h = max(0.2, wall_h - door_h)

        add_box(f"{name}_wall_L", (open_left - left_w * 0.5, 0, wall_h * 0.5), (left_w, wall_t, wall_h), wall_mat, parent=root)
        add_box(f"{name}_wall_R", (open_right + right_w * 0.5, 0, wall_h * 0.5), (right_w, wall_t, wall_h), wall_mat, parent=root)
        add_box(f"{name}_wall_T", ((open_left + open_right) * 0.5, 0, door_h + top_h * 0.5), (open_right - open_left, wall_t, top_h), wall_mat, parent=root)

        # Frame jambs (slight thickness offset avoids coplanar z-fighting at corners)
        add_box(f"{name}_jamb_L", (open_left + 0.04, 0, door_h * 0.5), (0.08, wall_t + 0.04, door_h - 0.08), wood_mat, parent=root)
        add_box(f"{name}_jamb_M", (-door_w * 0.5, 0, door_h * 0.5), (0.08, wall_t + 0.04, door_h - 0.08), wood_mat, parent=root)
        add_box(f"{name}_jamb_R", (open_right - 0.04, 0, door_h * 0.5), (0.08, wall_t + 0.04, door_h - 0.08), wood_mat, parent=root)
        add_box(f"{name}_header", ((open_left + open_right) * 0.5, 0, door_h - 0.04), (open_right - open_left, wall_t + 0.055, 0.08), wood_mat, parent=root)

        # Side stormy glass window
        if win_w > 0.05:
            sill_h = 0.85
            add_box(f"{name}_win_sill", (-door_w * 0.5 - win_w * 0.5, 0, sill_h * 0.5), (win_w, wall_t, sill_h), wall_mat, parent=root)
            add_box(f"{name}_win_glass", (-door_w * 0.5 - win_w * 0.5, 0, sill_h + (door_h - sill_h) * 0.5), (win_w - 0.06, 0.04, door_h - sill_h - 0.08), glass_mat, parent=root)

        # Hinged door slab pivoted at left jamb (-door_w/2)
        hinge = bpy.data.objects.new(f"{name}_hinge", None)
        bpy.context.collection.objects.link(hinge)
        hinge.parent = root
        hinge.location = (-door_w * 0.5, 0, 0)
        hinge.rotation_euler = Euler((0, 0, math.radians(open_deg)), "XYZ")
        add_box(f"{name}_door_slab", (door_w * 0.5, 0, door_h * 0.5), (door_w - 0.04, 0.055, door_h - 0.04), wood_mat, parent=hinge)
        add_cyl(f"{name}_handle", (door_w - 0.12, -0.06, 1.02), 0.025, 0.14, metal_mat, rot_deg=(90, 0, 0), parent=hinge)
        return root

    if kind == "food_cart":
        root = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(root)
        root.location = loc
        root.rotation_euler = Euler([math.radians(a) for a in rot], "XYZ")

        steel = make_material(f"Mat_{name}_steel", "#9aa4ad", roughness=0.35, metallic=0.75)
        sign_glow = make_material(f"Mat_{name}_sign", "#fff2d6", roughness=0.3, emission=2.6)
        red_trim = make_material(f"Mat_{name}_red", "#cc2222", roughness=0.45, emission=0.4)
        pot_food = make_material(f"Mat_{name}_pot", "#8b4513", roughness=0.35)
        tire = make_material(f"Mat_{name}_tire", "#1a1c20", roughness=0.85)

        add_box(f"{name}_body", (0, 0, 0.62), (1.45, 0.76, 0.72), steel, parent=root)
        # Corner posts + canopy
        for sx in (-0.68, 0.68):
            for sy in (-0.34, 0.34):
                add_cyl(f"{name}_post_{sx}_{sy}", (sx, sy, 1.48), 0.022, 1.05, steel, parent=root)
        add_box(f"{name}_roof", (0, 0, 2.02), (1.68, 1.02, 0.06), steel, parent=root)
        # Glowing lightbox sign
        add_box(f"{name}_lightbox", (0, 0.36, 1.78), (1.18, 0.08, 0.36), sign_glow, parent=root)
        add_box(f"{name}_sign_bar", (0, 0.405, 1.78), (0.86, 0.015, 0.14), red_trim, parent=root)
        # Steaming pot on counter
        add_cyl(f"{name}_pot", (0.28, 0.0, 1.12), 0.24, 0.30, steel, parent=root)
        add_cyl(f"{name}_broth", (0.28, 0.0, 1.24), 0.22, 0.04, pot_food, parent=root)
        # Wheels
        for sx in (-0.56, 0.56):
            add_cyl(f"{name}_wheel_{sx}", (sx, 0.0, 0.28), 0.28, 0.07, tire, rot_deg=(0, 90, 0), parent=root)
        return root

    return add_box(name, loc, item.get("size", [1, 1, 1]), mat, rot_deg=rot)


def build_tidewalker(actor: dict) -> dict:
    """Six-footed coastal animal. +Y faces forward, foot soles touch local z=0."""
    aid = actor["id"]
    root = bpy.data.objects.new(f"Actor_{aid}", None)
    bpy.context.collection.objects.link(root)
    height = float(actor.get("height_m", 1.72))
    root.scale = (height,) * 3
    shell = make_material(f"{aid}_shell", actor.get("coat_color", "#698083"), roughness=0.39)
    dark = make_material(f"{aid}_dark", actor.get("skin_color", "#24373b"), roughness=0.3)
    ivory = make_material(f"{aid}_ivory", actor.get("accent_color", "#c3c6ab"), roughness=0.6)
    eye = make_material(f"{aid}_light", "#63d5de", emission=1.2)
    pose = actor.get("pose", "planted")
    if pose not in {"planted", "stride", "tucked", "landing"}:
        raise ValueError(f"Unknown tidewalker pose: {pose}")
    compression = 0.14 if pose == "landing" else 0
    back = 0.59 - compression
    add_sphere(f"{aid}_body", (0, 0, back), (0.41, 0.67, 0.25), dark, root)
    for i in range(-2, 3):
        factor = 1 - 0.07 * i * i
        plate = add_sphere(f"{aid}_plate_{i}", (0, i * 0.23, back + 0.17 * factor),
                           (0.49 * factor, 0.24, 0.24 * factor), shell if i else ivory, root)
        plate.rotation_euler.x = math.radians(-i * 12)
    # Taper the tail and use the same movable head convention as the human proxy.
    for i in range(3):
        add_sphere(f"{aid}_tail_{i}", (0, -0.65 - i * 0.20, back - i * 0.055),
                   (0.20 - i * 0.065, 0.24, 0.14 - i * 0.04), shell, root)
    pivot = bpy.data.objects.new(f"{aid}_head_pivot", None)
    bpy.context.collection.objects.link(pivot)
    pivot.parent = root
    pivot.location = (0, 0.56, back + 0.05)
    add_sphere(f"{aid}_snout", (0, 0.16, 0), (0.29, 0.32, 0.18), dark, pivot)
    add_sphere(f"{aid}_brow", (0, 0.18, 0.12), (0.33, 0.29, 0.095), ivory, pivot)
    for side in (-1, 1):
        add_sphere(f"{aid}_eye_{side}", (side * 0.22, 0.367, 0.04), (0.065, 0.035, 0.035), eye, pivot)
        for row in range(-1, 2):
            # A folded leg lifts off the ground. The other tripod supports the body.
            lifting = pose == "tucked" or (pose == "stride" and side == (1 if row == 0 else -1))
            lift = 0.26 if lifting else 0
            hip = Vector((side * 0.32, row * 0.36, back))
            knee = Vector((side * (0.57 if lifting else 0.72), row * 0.49, back - 0.035))
            foot = Vector((side * (0.53 if lifting else 0.82), row * 0.64 + lift * 0.4, 0.055 + lift))
            tag = f"{aid}_{side}_{row}"
            add_limb(tag + "_upper", hip, knee, 0.077, dark, root)
            add_sphere(tag + "_joint", knee, 0.104, shell, root)
            add_limb(tag + "_shin", knee, foot, 0.054, shell, root)
            add_sphere(tag + "_foot", foot, (0.085, 0.125, 0.055), dark, root)
    return {"id": aid, "root": root, "head_pivot": pivot,
            "eye_height_z": (back + 0.09) * height, "spec": actor}


def build_actor(actor: dict) -> dict:
    """Create a color-coded, realistically proportioned articulated humanoid mannequin."""
    if actor.get("kind") == "tidewalker":
        return build_tidewalker(actor)
    aid = actor["id"]
    h = float(actor.get("height_m", 1.72))
    s = h / 1.72  # proportional scale relative to 1.72m adult

    root = bpy.data.objects.new(f"Actor_{aid}", None)
    bpy.context.collection.objects.link(root)

    skin_m = make_material(f"Mat_{aid}_skin", actor.get("skin_color", "#d8ab8a"), roughness=0.62)
    hair_m = make_material(f"Mat_{aid}_hair", actor.get("hair_color", "#202226"), roughness=0.80)
    coat_m = make_material(f"Mat_{aid}_coat", actor.get("coat_color", "#22324a"), roughness=0.68)
    shirt_m = make_material(f"Mat_{aid}_shirt", actor.get("shirt_color", "#e8e8ea"), roughness=0.75)
    pants_m = make_material(f"Mat_{aid}_pants", actor.get("pants_color", "#262a33"), roughness=0.78)
    accent_m = make_material(f"Mat_{aid}_accent", actor.get("accent_color", actor.get("coat_color", "#22324a")), roughness=0.72)

    pose = actor.get("pose", "standing")
    is_sit = pose == "sitting_stool"
    hip_z = (0.48 if is_sit else 0.90) * s
    lean_deg = 15.0 if pose == "running_stride" else (10.0 if pose == "grabbing_arm" else (8.0 if pose == "leaning_brace" else 0.0))

    # Torso pivot at pelvis
    torso_root = bpy.data.objects.new(f"Actor_{aid}_torso_root", None)
    bpy.context.collection.objects.link(torso_root)
    torso_root.parent = root
    torso_root.location = (0, 0, hip_z)
    torso_root.rotation_euler = Euler((math.radians(-lean_deg), 0, 0), "XYZ")

    shoulder_z = 0.50 * s
    neck_z = 0.57 * s
    head_z = 0.69 * s
    sh_w = 0.21 * s

    # Pelvis & organic smooth torso (avoid boxy silhouettes so AI image models produce natural shoulders/cloth)
    add_sphere(f"{aid}_pelvis", (0, 0, 0.0), (0.16 * s, 0.105 * s, 0.10 * s), pants_m, parent=torso_root)
    add_sphere(f"{aid}_chest", (0, 0.01 * s, 0.34 * s), (0.195 * s, 0.12 * s, 0.23 * s), coat_m, parent=torso_root)
    add_cyl(f"{aid}_waist", (0, 0.005 * s, 0.15 * s), 0.145 * s, 0.24 * s, coat_m, parent=torso_root)
    # Distinct inner shirt strip (front +Y) so torso facing is unmistakably clear!
    add_sphere(f"{aid}_shirt_front", (0, 0.092 * s, 0.31 * s), (0.09 * s, 0.042 * s, 0.21 * s), shirt_m, parent=torso_root)
    if actor.get("has_apron"):
        add_sphere(f"{aid}_apron", (0, 0.105 * s, 0.15 * s), (0.145 * s, 0.045 * s, 0.28 * s), accent_m, parent=torso_root)
    if actor.get("has_coat_skirt"):
        add_cyl(f"{aid}_raincoat_skirt", (0, 0, -0.10 * s), 0.21 * s, 0.36 * s, coat_m, parent=torso_root)

    # Neck + Head pivot (so look_at can aim head independently!)
    add_cyl(f"{aid}_neck", (0, 0, neck_z), 0.055 * s, 0.11 * s, skin_m, parent=torso_root)
    head_pivot = bpy.data.objects.new(f"Actor_{aid}_head_pivot", None)
    bpy.context.collection.objects.link(head_pivot)
    head_pivot.parent = torso_root
    head_pivot.location = (0, 0, head_z)

    # Head ellipsoid + nose ridge pointing +Y + hair crown
    add_sphere(f"{aid}_head", (0, 0, 0), (0.095 * s, 0.112 * s, 0.122 * s), skin_m, parent=head_pivot)
    add_box(f"{aid}_nose", (0, 0.112 * s, -0.008 * s), (0.024 * s, 0.036 * s, 0.038 * s), skin_m, parent=head_pivot)
    add_sphere(f"{aid}_hair", (0, -0.014 * s, 0.038 * s), (0.098 * s, 0.110 * s, 0.092 * s), hair_m, parent=head_pivot)

    # Arms (local coordinates in torso_root)
    l_sh = Vector((-sh_w, 0, shoulder_z))
    r_sh = Vector((sh_w, 0, shoulder_z))
    if pose == "reaching_door":
        l_el, l_ha = Vector((-sh_w - 0.05 * s, 0.24 * s, shoulder_z - 0.10 * s)), Vector((-sh_w - 0.04 * s, 0.48 * s, shoulder_z - 0.18 * s))
        r_el, r_ha = Vector((sh_w + 0.06 * s, -0.04 * s, shoulder_z - 0.22 * s)), Vector((sh_w + 0.05 * s, 0.10 * s, shoulder_z - 0.40 * s))
    elif pose == "grabbing_arm":
        l_el, l_ha = Vector((-sh_w + 0.02 * s, 0.24 * s, shoulder_z - 0.08 * s)), Vector((-0.08 * s, 0.50 * s, shoulder_z - 0.06 * s))
        r_el, r_ha = Vector((sh_w - 0.02 * s, 0.24 * s, shoulder_z - 0.08 * s)), Vector((0.08 * s, 0.50 * s, shoulder_z - 0.06 * s))
    elif pose == "running_stride":
        l_el, l_ha = Vector((-sh_w - 0.06 * s, 0.18 * s, shoulder_z - 0.18 * s)), Vector((-sh_w - 0.04 * s, 0.36 * s, shoulder_z - 0.06 * s))
        r_el, r_ha = Vector((sh_w + 0.06 * s, -0.18 * s, shoulder_z - 0.20 * s)), Vector((sh_w + 0.06 * s, -0.04 * s, shoulder_z - 0.34 * s))
    elif pose == "arms_crossed":
        l_el, l_ha = Vector((-sh_w - 0.04 * s, 0.08 * s, shoulder_z - 0.24 * s)), Vector((0.12 * s, 0.16 * s, shoulder_z - 0.20 * s))
        r_el, r_ha = Vector((sh_w + 0.04 * s, 0.08 * s, shoulder_z - 0.24 * s)), Vector((-0.12 * s, 0.18 * s, shoulder_z - 0.22 * s))
    elif pose in ("leaning_brace", "pushing_bowl", "sitting_stool"):
        l_el, l_ha = Vector((-sh_w - 0.03 * s, 0.16 * s, shoulder_z - 0.20 * s)), Vector((-0.12 * s, 0.36 * s, shoulder_z - 0.26 * s))
        r_el, r_ha = Vector((sh_w + 0.03 * s, 0.16 * s, shoulder_z - 0.20 * s)), Vector((0.12 * s, 0.36 * s, shoulder_z - 0.26 * s))
    elif pose == "holding_mic":
        l_el, l_ha = Vector((-sh_w - 0.04 * s, 0.04 * s, shoulder_z - 0.26 * s)), Vector((-sh_w - 0.02 * s, 0.10 * s, shoulder_z - 0.48 * s))
        r_el, r_ha = Vector((sh_w + 0.02 * s, 0.20 * s, shoulder_z - 0.16 * s)), Vector((0.06 * s, 0.36 * s, shoulder_z - 0.02 * s))
        mic_m = make_material(f"Mat_{aid}_mic", "#121216", roughness=0.9)
        add_cyl(f"{aid}_mic", (0.06 * s, 0.38 * s, shoulder_z + 0.07 * s), 0.026 * s, 0.18 * s, mic_m, rot_deg=(20, 0, 0), parent=torso_root)
    else:
        l_el, l_ha = Vector((-sh_w - 0.04 * s, 0.02 * s, shoulder_z - 0.26 * s)), Vector((-sh_w - 0.04 * s, 0.05 * s, shoulder_z - 0.52 * s))
        r_el, r_ha = Vector((sh_w + 0.04 * s, 0.02 * s, shoulder_z - 0.26 * s)), Vector((sh_w + 0.04 * s, 0.05 * s, shoulder_z - 0.52 * s))

    arm_r = 0.046 * s
    for side, sh, el, ha in (("L", l_sh, l_el, l_ha), ("R", r_sh, r_el, r_ha)):
        add_sphere(f"{aid}_sh_{side}", sh, arm_r * 1.15, coat_m, parent=torso_root)
        add_limb(f"{aid}_uarm_{side}", sh, el, arm_r, coat_m, parent=torso_root)
        add_limb(f"{aid}_farm_{side}", el, ha, arm_r * 0.88, coat_m, parent=torso_root)
        add_sphere(f"{aid}_hand_{side}", ha, arm_r * 0.92, skin_m, parent=torso_root)

    # Legs (local coordinates in root)
    l_hip = Vector((-0.095 * s, 0, hip_z - 0.04 * s))
    r_hip = Vector((0.095 * s, 0, hip_z - 0.04 * s))
    if is_sit:
        l_kn, l_ft = Vector((-0.11 * s, 0.36 * s, hip_z - 0.06 * s)), Vector((-0.11 * s, 0.38 * s, 0.05 * s))
        r_kn, r_ft = Vector((0.11 * s, 0.36 * s, hip_z - 0.06 * s)), Vector((0.11 * s, 0.38 * s, 0.05 * s))
    elif pose == "running_stride":
        l_kn, l_ft = Vector((-0.10 * s, 0.24 * s, hip_z - 0.36 * s)), Vector((-0.10 * s, 0.32 * s, 0.06 * s))
        r_kn, r_ft = Vector((0.10 * s, -0.20 * s, hip_z - 0.38 * s)), Vector((0.10 * s, -0.36 * s, 0.22 * s))
    else:
        l_kn, l_ft = Vector((-0.10 * s, 0.02 * s, hip_z * 0.52)), Vector((-0.10 * s, 0.02 * s, 0.04 * s))
        r_kn, r_ft = Vector((0.10 * s, 0.02 * s, hip_z * 0.52)), Vector((0.10 * s, 0.02 * s, 0.04 * s))

    leg_r = 0.064 * s
    for side, hi, kn, ft in (("L", l_hip, l_kn, l_ft), ("R", r_hip, r_kn, r_ft)):
        add_limb(f"{aid}_thigh_{side}", hi, kn, leg_r, pants_m, parent=root)
        add_limb(f"{aid}_shin_{side}", kn, ft, leg_r * 0.82, pants_m, parent=root)
        add_box(f"{aid}_foot_{side}", ft + Vector((0, 0.05 * s, 0)), (0.09 * s, 0.22 * s, 0.07 * s), pants_m, parent=root)

    return {
        "id": aid,
        "root": root,
        "head_pivot": head_pivot,
        "eye_height_z": hip_z + head_z,
        "spec": actor,
    }


def apply_actor_state(actor_obj: dict, state: dict, all_positions: dict[str, Vector]):
    root = actor_obj["root"]
    head_pivot = actor_obj["head_pivot"]
    loc = Vector(state.get("location", actor_obj["spec"].get("location", [0, 0, 0])))
    root.location = loc

    if "face_at" in state:
        tgt = Vector(state["face_at"])
        dv = tgt - loc
        yaw = math.atan2(-dv.x, dv.y)
    elif "yaw_deg" in state:
        yaw = math.radians(float(state["yaw_deg"]))
    else:
        yaw = 0.0
    root.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    # Independent head gaze toward look_at point or another actor ID
    look = state.get("look_at")
    head_pivot.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    if look is not None:
        if isinstance(look, str) and look in all_positions:
            target_world = all_positions[look]
        else:
            target_world = Vector(look)
        eye_world = loc + Vector((0, 0, actor_obj["eye_height_z"]))
        dv = target_world - eye_world
        if dv.length > 0.05:
            world_yaw = math.atan2(-dv.x, dv.y)
            rel_yaw = (world_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
            rel_yaw = max(math.radians(-68), min(math.radians(68), rel_yaw))
            horiz = math.hypot(dv.x, dv.y)
            pitch = max(math.radians(-28), min(math.radians(28), math.atan2(dv.z, max(0.05, horiz))))
            head_pivot.rotation_euler = Euler((pitch, 0.0, rel_yaw), "XYZ")


def add_lights(lights_spec: list[dict]):
    for idx, ls in enumerate(lights_spec):
        ltype = ls.get("type", "AREA").upper()
        ldata = bpy.data.lights.new(name=ls.get("name", f"Light_{idx}"), type=ltype)
        ldata.energy = float(ls.get("energy", 250.0))
        rgba = hex_to_rgba(ls.get("color", "#dce8ff"))
        ldata.color = rgba[:3]
        if ltype == "AREA":
            ldata.size = float(ls.get("size", 2.0))
        elif ltype == "SPOT":
            ldata.spot_size = math.radians(float(ls.get("spot_deg", 55.0)))
            ldata.spot_blend = 0.35
        elif ltype == "SUN":
            ldata.angle = math.radians(float(ls.get("angle_deg", 0.53)))
        lobj = bpy.data.objects.new(ldata.name, ldata)
        bpy.context.collection.objects.link(lobj)
        loc = Vector(ls.get("location", [2, -2, 3]))
        lobj.location = loc
        if "target" in ls:
            direction = Vector(ls["target"]) - loc
            lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def configure_render(scene, engine: str, samples: int, width: int, height: int, world_color: str):
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"

    if engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = max(8, samples)
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU" if engine == "cycles_gpu" else "CPU"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.use_denoising = True
        if engine == "cycles_cpu" and hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = False
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2

    world = bpy.data.worlds.new("PrevisWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = hex_to_rgba(world_color)
        bg.inputs[1].default_value = 0.35

    # Enable Mist pass for clean normalized depth maps (white=near, black=far)
    scene.view_layers[0].use_pass_mist = True
    world.mist_settings.use_mist = True
    world.mist_settings.falloff = "LINEAR"


def setup_depth_compositor(scene, depth_dir: Path, mask_indices: dict):
    scene.use_nodes = True
    scene.view_layers[0].use_pass_object_index = bool(mask_indices)
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    # Invert mist (0=near -> 1=white, 1=far -> 0=black) to match standard Depth Anything / ControlNet depth convention
    inv = nt.nodes.new("CompositorNodeInvert")
    inv.inputs["Fac"].default_value = 1.0
    nt.links.new(rl.outputs["Mist"], inv.inputs["Color"])

    fout = nt.nodes.new("CompositorNodeOutputFile")
    fout.base_path = str(depth_dir)
    fout.format.file_format = "PNG"
    fout.format.color_mode = "BW"
    fout.file_slots[0].path = "depth_"
    nt.links.new(inv.outputs["Color"], fout.inputs[0])
    outputs = {"depth": fout}
    for aid, index in mask_indices.items():
        mask = nt.nodes.new("CompositorNodeIDMask")
        mask.index = index
        mask.use_antialiasing = True
        nt.links.new(rl.outputs["IndexOB"], mask.inputs[0])
        target = nt.nodes.new("CompositorNodeOutputFile")
        target.base_path = str(depth_dir)
        target.format.file_format = "PNG"
        target.format.color_mode = "BW"
        target.format.color_management = "OVERRIDE"
        target.format.view_settings.view_transform = "Raw"
        nt.links.new(mask.outputs[0], target.inputs[0])
        outputs[f"mask_{aid}"] = target
    return outputs


def aim_camera(cam_obj, cam_spec: dict):
    loc = Vector(cam_spec["location"])
    tgt = Vector(cam_spec["target"])
    cam_obj.location = loc
    direction = tgt - loc
    rot_q = direction.to_track_quat("-Z", "Y")
    euler = rot_q.to_euler("XYZ")
    roll_deg = float(cam_spec.get("roll_deg", 0.0))
    if abs(roll_deg) > 1e-4:
        cam_obj.rotation_mode = "QUATERNION"
        cam_obj.rotation_quaternion = rot_q @ Euler((0.0, 0.0, math.radians(roll_deg)), "XYZ").to_quaternion()
    else:
        cam_obj.rotation_mode = "XYZ"
        cam_obj.rotation_euler = euler

    cam_obj.data.sensor_width = 36.0  # Full-frame 35mm cinema sensor
    cam_obj.data.lens = float(cam_spec.get("focal_mm", 35.0))
    cam_obj.data.clip_start = 0.05
    cam_obj.data.clip_end = 100.0

    fstop = cam_spec.get("dof_fstop")
    if fstop is not None:
        cam_obj.data.dof.use_dof = True
        cam_obj.data.dof.focus_distance = float(cam_spec.get("focus_distance", direction.length))
        cam_obj.data.dof.aperture_fstop = float(fstop)
    else:
        cam_obj.data.dof.use_dof = False
    return direction.length


def main():
    args = parse_args()
    spec, _, _ = read_scene(args.spec)
    shots = selected_shots(spec, args.only)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    depth_tmp = out_dir / "_depth_tmp"
    depth_tmp.mkdir(parents=True, exist_ok=True)

    clear_scene()
    scene = bpy.context.scene
    configure_render(
        scene, args.engine, args.samples, args.width, args.height,
        world_color=spec.get("world_color", "#141d29"),
    )
    mask_indices = {aid: i for i, aid in enumerate(spec.get("mask_actors", []), 1)}
    aux_outputs = setup_depth_compositor(scene, depth_tmp, mask_indices)

    for idx, sp in enumerate(spec.get("set_pieces", [])):
        build_set_piece(sp, idx)

    actors_by_id = {a["id"]: a for a in spec.get("actors", [])}
    # Build each pose only once. All poses for one actor share its object index.
    poses = {}
    add_lights(spec.get("lights", [
        {"name": "KeyStorm", "type": "AREA", "location": [-2.2, -1.5, 2.8], "target": [0, 0, 1.3], "energy": 320, "size": 2.4, "color": "#a8ccff"},
        {"name": "WarmRim", "type": "AREA", "location": [2.2, 1.8, 2.2], "target": [0, 0, 1.3], "energy": 220, "size": 1.4, "color": "#ffbf73"},
    ]))

    cam_data = bpy.data.cameras.new("DirectorCam")
    cam_obj = bpy.data.objects.new("DirectorCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    rendered = []

    for shot in shots:
        sid = shot["id"]
        keys = shot_keyframes(shot, actors_by_id)
        shot_out = {"id": sid, "focal_mm": shot["camera"].get("focal_mm", 35.0), "files": {},
                    "guide_indices": guide_indices(shot, [tag for tag, _, _ in keys]), "states": {}}
        for tag, cam_spec, act_overrides in keys:
            actor_objs = {}
            for aid, state in act_overrides.items():
                key = (aid, state.get("pose"), state.get("height_m"), state.get("kind"))
                if key not in poses:
                    model = build_actor(state)
                    for part in model["root"].children_recursive:
                        if part.type == "MESH":
                            part.pass_index = mask_indices.get(aid, 0)
                    poses[key] = model
                actor_objs[aid] = poses[key]
            for model in poses.values():
                hidden = model is not actor_objs[model["id"]]
                for part in [model["root"], *model["root"].children_recursive]:
                    part.hide_render = hidden
                    part.hide_viewport = hidden
            # Precompute world eye positions for look_at references
            eye_map = {}
            for aid, aobj in actor_objs.items():
                st = act_overrides.get(aid, {})
                loc = Vector(st.get("location", aobj["spec"].get("location", [0, 0, 0])))
                eye_map[aid] = loc + Vector((0, 0, aobj["eye_height_z"]))
            for aid, aobj in actor_objs.items():
                apply_actor_state(aobj, act_overrides.get(aid, {}), eye_map)

            dist = aim_camera(cam_obj, cam_spec)
            scene.world.mist_settings.start = max(0.25, float(cam_spec.get("depth_near", spec.get("depth_near", dist * 0.22))))
            scene.world.mist_settings.depth = max(2.0, float(cam_spec.get("depth_span", spec.get("depth_span", dist * 2.4))))
            shot_out["states"][tag] = {"camera": cam_spec, "actors": act_overrides,
                                       "depth_near": scene.world.mist_settings.start,
                                       "depth_span": scene.world.mist_settings.depth}

            wb_path = out_dir / f"{sid}_{tag}_whitebox.png"
            scene.frame_set(1)
            scene.render.filepath = str(wb_path)
            for channel, node in aux_outputs.items():
                node.file_slots[0].path = f"{sid}_{tag}_{channel}_"
            bpy.ops.render.render(write_still=True)

            for channel in aux_outputs:
                target = out_dir / f"{sid}_{tag}_{channel}.png"
                (depth_tmp / f"{sid}_{tag}_{channel}_0001.png").replace(target)
                shot_out["files"][f"{tag}_{channel}"] = str(target)
            shot_out["files"][f"{tag}_whitebox"] = str(wb_path)
            print(f"[BLENDER_OK] {sid}:{tag} -> {wb_path.name} (focal={cam_spec.get('focal_mm')}mm, dist={dist:.2f}m)", flush=True)

        rendered.append(shot_out)

    # Clean empty temp dir
    try:
        depth_tmp.rmdir()
    except OSError:
        pass

    blend_path = out_dir / f"{spec.get('scene_id', 'scene')}.blend"
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    summary = {
        "blender_version": bpy.app.version_string,
        "engine": args.engine,
        "samples": args.samples,
        "resolution": [args.width, args.height],
        "mask_indices": mask_indices,
        "lights": spec.get("lights", []),
        "units": "m",
        "blend_file": str(blend_path) if args.save_blend else None,
        "shots": rendered,
    }
    (out_dir / "blender_render_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
