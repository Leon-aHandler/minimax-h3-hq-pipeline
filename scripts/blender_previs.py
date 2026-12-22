"""Host CLI for headless Blender 3D whitebox previs, 180-degree axis checking, and overhead floorplan rendering."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def read_scene(path: Path) -> tuple[dict, dict, Path | None]:
    """Resolve library defaults identically on the host and inside Blender."""
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    library = {}
    library_path = None
    if "asset_library" in spec:
        library_path = (path.parent / spec["asset_library"]).resolve(strict=True)
        library = json.loads(library_path.read_text(encoding="utf-8-sig"))
        # Explicit scene values replace the whole default, including light lists.
        defaults = library.get("scene", {})
        for key in ("world_color", "lights", "set_pieces", "depth_near", "depth_span"):
            if key in defaults:
                spec.setdefault(key, defaults[key])
    assets = library.get("assets", {})
    ids = set()
    for actor in spec.get("actors", []):
        aid = actor["id"]
        if aid in ids:
            raise ValueError(f"Duplicate actor ID: {aid}")
        ids.add(aid)
        if "asset" in actor:
            key = actor["asset"]
            if key not in assets:
                raise ValueError(f"Unknown asset: {key}")
            for prop, value in assets[key].get("proxy", {}).items():
                if prop not in {"id", "asset"}:
                    actor.setdefault(prop, value)
        if float(actor.get("height_m", 1.72)) <= 0:
            raise ValueError(f"Invalid height for {aid}")
    masks = spec.get("mask_actors", [])
    if (not isinstance(masks, list) or len(masks) != len(set(masks))
            or any(aid not in ids or not re.fullmatch(r"[\w-]+", aid) for aid in masks)):
        raise ValueError("mask_actors must name distinct actors with filename-safe IDs")
    return spec, assets, library_path


def selected_shots(spec: dict, only: list[str] | None) -> list[dict]:
    shots = spec.get("shots", [])
    requested = set(only or [])
    unknown = requested - {shot["id"] for shot in shots}
    if unknown:
        raise ValueError(f"Unknown shot IDs: {', '.join(sorted(unknown))}")
    if not shots:
        raise ValueError("Scene contains no shots")
    return [shot for shot in shots if not requested or shot["id"] in requested]


def shot_keyframes(shot: dict, actors: dict) -> list[tuple[str, dict, dict]]:
    """Resolve the same camera and per-actor state for the host and Blender worker."""
    def apply_overrides(base, overrides):
        result = base.copy()
        for aid, patch in (overrides or {}).items():
            if aid not in base:
                raise ValueError(f"Unknown actor {aid} in {shot['id']}")
            state = {**base[aid], **patch}
            # In the renderer face_at takes precedence over yaw_deg.
            if "yaw_deg" in patch and "face_at" not in patch:
                state.pop("face_at", None)
            result[aid] = state
        return result

    start = apply_overrides(actors, shot.get("actors"))
    keyframes = [("start", shot["camera"], start)]
    for tag in ("mid", "end"):
        camera_patch, actor_patch = shot.get(f"{tag}_camera"), shot.get(f"{tag}_actors")
        if camera_patch or actor_patch or (tag == "mid" and "mid_frame_idx" in shot):
            # Both inherit from the opening state. An airborne pose never leaks into the landing.
            camera = {**shot["camera"], **(camera_patch or {})}
            keyframes.append((tag, camera, apply_overrides(start, actor_patch)))
    return keyframes


def guide_indices(shot: dict, tags: list[str]) -> dict[str, int | None]:
    """Zero-based image guide indices. Blender-only specs may omit a duration."""
    frames = shot.get("h3", {}).get("frames")
    result = {"start": 0}
    if "mid" in tags:
        idx = shot.get("mid_frame_idx", frames // 2 if frames else None)
        if (type(idx) is not int or idx <= 0
                or (frames is not None and idx >= frames - int("end" in tags))):
            raise ValueError("mid_frame_idx must be a positive frame inside the shot, distinct from end")
        result["mid"] = idx
    if "end" in tags:
        result["end"] = frames - 1 if frames is not None else None
    return result


def check_180_axis(spec: dict) -> dict:
    """Verify whether all cameras in the scene stay on the same side of the primary 180-degree line of action."""
    pair = spec.get("axis_pair")
    actors_by_id = {a["id"]: a for a in spec.get("actors", [])}
    if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(aid not in actors_by_id for aid in pair):
        return {"checked": False, "reason": "No valid two-actor axis_pair specified in scene spec"}

    sides = []
    for shot in spec.get("shots", []):
        for tag, cam, actors in shot_keyframes(shot, actors_by_id):
            ax, ay = map(float, actors[pair[0]]["location"][:2])
            bx, by = map(float, actors[pair[1]]["location"][:2])
            dx, dy = bx - ax, by - ay
            if math.hypot(dx, dy) < 1e-6:
                return {"checked": False, "reason": f"Coincident axis actors at {shot['id']}:{tag}"}
            cx, cy = float(cam["location"][0]), float(cam["location"][1])
            cross = dx * (cy - ay) - dy * (cx - ax)
            side = "LEFT" if cross > 1e-3 else ("RIGHT" if cross < -1e-3 else "ON_AXIS")
            sides.append({"shot": f"{shot['id']}:{tag}", "camera_xy": [round(cx, 2), round(cy, 2)], "cross": round(cross, 3), "side": side})

    non_axis = {s["side"] for s in sides if s["side"] != "ON_AXIS"}
    if not non_axis:
        return {"checked": False, "reason": "No off-axis cameras", "cameras": sides}
    axis_ok = len(non_axis) <= 1
    return {
        "checked": True,
        "axis_pair": pair,
        "axis_ok": axis_ok,
        "warning": None if axis_ok else "Detected cameras on BOTH sides of the 180-degree line of action (potential axis jump / 越轴)!",
        "cameras": sides,
    }


def draw_overhead_floorplan(spec: dict, axis_report: dict, out_png: Path, font_path: Path):
    """Render an annotated cinema director overhead blocking & camera floorplan (俯视站位与180°轴线机位图)."""
    # The worker imports the geometry helpers with Blender's embedded Python.
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1440, 1000
    img = Image.new("RGB", (W, H), "#0d131d")
    draw = ImageDraw.Draw(img)
    bold_path = font_path.with_name("msyhbd.ttc")
    hfont = ImageFont.truetype(str(bold_path if bold_path.is_file() else font_path), 28)
    lfont = ImageFont.truetype(str(font_path), 17)
    sfont = ImageFont.truetype(str(font_path), 14)

    # Collect world XY bounds from set pieces, actors, and cameras
    pts = []
    for sp in spec.get("set_pieces", []):
        x, y = float(sp.get("location", [0, 0, 0])[0]), float(sp.get("location", [0, 0, 0])[1])
        sz = sp.get("size", [sp.get("wall_width", 1.5), 1.5, 1.0])
        if sp.get("type", "box") == "box" and sz[2] < 0.15:
            continue  # Don't zoom out to frame a ground plane that won't be drawn.
        pts.extend([(x - sz[0] * 0.5, y - sz[1] * 0.5), (x + sz[0] * 0.5, y + sz[1] * 0.5)])
    actors_by_id = {a["id"]: a for a in spec.get("actors", [])}
    shots = [(sh, shot_keyframes(sh, actors_by_id)) for sh in spec.get("shots", [])]
    for _, keyframes in shots:
        for _, cam, actors in keyframes:
            pts.extend(tuple(map(float, cam[key][:2])) for key in ("location", "target"))
            pts.extend(tuple(map(float, actor["location"][:2])) for actor in actors.values())
    if not pts:
        pts = [(-3, -3), (3, 3)]

    min_x = min(p[0] for p in pts) - 1.2
    max_x = max(p[0] for p in pts) + 1.2
    min_y = min(p[1] for p in pts) - 1.2
    max_y = max(p[1] for p in pts) + 1.2
    span = max(max_x - min_x, max_y - min_y, 3.0)
    cx_w = (min_x + max_x) * 0.5
    cy_w = (min_y + max_y) * 0.5

    pad_top, pad_side, pad_bot = 86, 64, 54
    scale = min((W - 2 * pad_side) / span, (H - pad_top - pad_bot) / span)

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        px = W * 0.5 + (wx - cx_w) * scale
        py = pad_top + (H - pad_top - pad_bot) * 0.5 - (wy - cy_w) * scale
        return (px, py)

    # 1m blueprint grid
    for gx in range(int(math.floor(min_x)) - 2, int(math.ceil(max_x)) + 3):
        p0, p1 = to_px(gx, min_y - 2), to_px(gx, max_y + 2)
        draw.line([p0, p1], fill="#192334", width=1)
    for gy in range(int(math.floor(min_y)) - 2, int(math.ceil(max_y)) + 3):
        p0, p1 = to_px(min_x - 2, gy), to_px(max_x + 2, gy)
        draw.line([p0, p1], fill="#192334", width=1)

    # Draw set pieces
    for sp in spec.get("set_pieces", []):
        kind = sp.get("type", "box")
        x, y = float(sp.get("location", [0, 0, 0])[0]), float(sp.get("location", [0, 0, 0])[1])
        if kind == "box" and sp.get("size", [1, 1, 1])[2] < 0.15:
            continue  # Skip floor slabs in wireframe overlay
        if kind == "doorway":
            ww = float(sp.get("wall_width", 4.5))
            dw = float(sp.get("door_width", 0.92))
            pL, pR = to_px(x - ww * 0.5, y), to_px(x + ww * 0.5, y)
            dL, dR = to_px(x - dw * 0.5, y), to_px(x + dw * 0.5, y)
            draw.line([pL, dL], fill="#6b7a90", width=7)
            draw.line([dR, pR], fill="#6b7a90", width=7)
            # Open door leaf
            ang = math.radians(float(sp.get("door_open_deg", 28.0)))
            leaf = to_px(x - dw * 0.5 + dw * math.cos(ang), y + dw * math.sin(ang))
            draw.line([dL, leaf], fill="#d49254", width=5)
            draw.text((dL[0] - 20, dL[1] - 26), sp.get("name", "doorway"), font=sfont, fill="#d49254")
        elif kind == "food_cart":
            p0, p1 = to_px(x - 0.72, y + 0.38), to_px(x + 0.72, y - 0.38)
            draw.rectangle([p0, p1], outline="#f0b84c", fill="#26241d", width=3)
            draw.text((p0[0] + 6, p0[1] + 6), "猪脚饭餐车", font=sfont, fill="#f7d58b")
        else:
            sz = sp.get("size", [0.6, 0.6, 0.6])
            p0, p1 = to_px(x - sz[0] * 0.5, y + sz[1] * 0.5), to_px(x + sz[0] * 0.5, y - sz[1] * 0.5)
            draw.rectangle([p0, p1], outline="#516278", fill="#182230", width=2)

    # Draw actor labels and the axis at the first shot's starting positions.
    if shots:
        _, first_keyframes = shots[0]
        _, _, actors_by_id = first_keyframes[0]
    pair = axis_report.get("axis_pair")
    if pair:
        a_xy = actors_by_id[pair[0]]["location"]
        b_xy = actors_by_id[pair[1]]["location"]
        dx, dy = b_xy[0] - a_xy[0], b_xy[1] - a_xy[1]
        L = max(1e-3, math.hypot(dx, dy))
        ux, uy = dx / L, dy / L
        for step in range(-30, 31, 2):
            q0 = to_px(a_xy[0] + ux * step * 0.25, a_xy[1] + uy * step * 0.25)
            q1 = to_px(a_xy[0] + ux * (step + 1) * 0.25, a_xy[1] + uy * (step + 1) * 0.25)
            draw.line([q0, q1], fill="#e04f5f", width=2)

    # Draw actors with facing arrows
    for a in actors_by_id.values():
        ax, ay = float(a["location"][0]), float(a["location"][1])
        px, py = to_px(ax, ay)
        r = 17
        col = a.get("coat_color", "#62a8ff")
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col, outline="#ffffff", width=2)
        if "face_at" in a:
            ang = math.atan2(a["face_at"][1] - ay, a["face_at"][0] - ax)
        else:
            ang = math.radians(float(a.get("yaw_deg", 0.0)) + 90.0)
        tip = to_px(ax + 0.55 * math.cos(ang), ay + 0.55 * math.sin(ang))
        draw.line([(px, py), tip], fill="#ffffff", width=3)
        draw.text((px + 20, py - 12), f"{a.get('label', a['id'])} ({a.get('height_m', 1.72)}m)", font=lfont, fill="#f3f6fb")

    # Draw cameras & FOV cones
    cam_colors = ["#44d9ff", "#65f092", "#ffbe44", "#d87cff", "#ff758f"]
    for idx, (sh, keyframes) in enumerate(shots):
        col = cam_colors[idx % len(cam_colors)]
        for tag, cam, actors in keyframes:
            for aid, actor in actors.items():
                ax, ay = actor["location"][:2]
                if actor["location"][:2] != actors_by_id[aid]["location"][:2]:
                    px, py = to_px(ax, ay)
                    draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline=col, width=2)
                    draw.text((px + 8, py), f"{aid} {sh['id']}:{tag}", font=sfont, fill=col)
            cx, cy, cz = [float(v) for v in cam["location"]]
            tx, ty = float(cam["target"][0]), float(cam["target"][1])
            focal = float(cam.get("focal_mm", 35.0))
            half_fov = math.atan(18.0 / focal)
            aim = math.atan2(ty - cy, tx - cx)
            cpx = to_px(cx, cy)
            for sign in (-1, 1):
                ray = to_px(cx + 2.2 * math.cos(aim + sign * half_fov), cy + 2.2 * math.sin(aim + sign * half_fov))
                draw.line([cpx, ray], fill=col, width=2)
            draw.polygon([(cpx[0], cpx[1] - 10), (cpx[0] - 9, cpx[1] + 8), (cpx[0] + 9, cpx[1] + 8)], fill=col, outline="#0d131d")
            y_off = {"start": -9, "mid": 16, "end": -34}[tag]
            draw.text((cpx[0] + 12, cpx[1] + y_off), f"{sh['id']}:{tag} {int(focal)}mm (H={cz:.2f}m)", font=sfont, fill=col)
        if len(keyframes) > 1:
            draw.line([to_px(*cam["location"][:2]) for _, cam, _ in keyframes], fill="#ffffff", width=2)
            for aid in actors_by_id:
                draw.line([to_px(*state[aid]["location"][:2]) for _, _, state in keyframes],
                          fill=col, width=2)

    # Header bar
    if not axis_report.get("checked"):
        status_txt, status_col = "180° 轴线未校验 (UNCHECKED)", "#ffbe44"
    elif axis_report["axis_ok"]:
        status_txt, status_col = "180° 轴线校验通过 (PASS)", "#65f092"
    else:
        status_txt, status_col = "180° 轴线检测到越轴 (WARNING)", "#ff6b6b"
    draw.text((28, 18), f"Blender 3D 导演俯视站位与机位图 — {spec.get('title', spec.get('scene_id', 'Scene'))}", font=hfont, fill="#f8f9fc")
    draw.text((28, 54), f"红虚线 = 180° 关系轴线 | 网格 = 1.0m × 1.0m | {status_txt}", font=lfont, fill=status_col)
    for lamp in spec.get("lights", []):
        if lamp.get("type", "").upper() == "SUN" and "target" in lamp:
            dx, dy = [lamp["target"][i] - lamp["location"][i] for i in (0, 1)]
            if math.hypot(dx, dy) > 1e-6:
                ang = math.atan2(-dy, dx)
                origin = (W - 95, 62)
                tip = (origin[0] + 40 * math.cos(ang), origin[1] + 40 * math.sin(ang))
                draw.text((W - 245, 50), "阳光照射方向", font=lfont, fill="#f3c586")
                draw.line([origin, tip], fill="#f3c586", width=3)
                for edge in (ang - 0.6, ang + 0.6):
                    draw.line([tip, (tip[0] - 10 * math.cos(edge), tip[1] - 10 * math.sin(edge))],
                              fill="#f3c586", width=3)
            break

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def main():
    from config_loader import load_config, resolve_binary

    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="Declarative 3D scene/blocking JSON file")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for whitebox PNGs, depth PNGs, floorplan, and .blend")
    parser.add_argument("--only", nargs="*", default=None, help="Only render selected shot IDs")
    parser.add_argument("--engine", choices=("cycles_cpu", "cycles_gpu", "eevee"), default="cycles_cpu")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    spec_path = args.spec.resolve(strict=True)
    try:
        spec, _, library = read_scene(spec_path)
        shots = selected_shots(spec, args.only)
        actors = {a["id"]: a for a in spec.get("actors", [])}
        indices = {s["id"]: guide_indices(s, [tag for tag, _, _ in shot_keyframes(s, actors)]) for s in shots}
        if spec.get("mask_actors") and args.engine == "eevee":
            raise ValueError("Object index masks require Cycles")
        axis_report = check_180_axis(spec)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    blender_exe = resolve_binary(cfg.get("blender", "blender"), "blender")

    if args.dry_run:
        payload = {
            "dry_run": True,
            "blender_exe": str(blender_exe),
            "blender_exists": blender_exe.is_file(),
            "spec": str(spec_path),
            "shots": [s["id"] for s in shots],
            "guide_indices": indices,
            "mask_actors": spec.get("mask_actors", []),
            "candidate_seeds": {s["id"]: s["flux"].get("seeds", [s["flux"].get("seed")])
                                for s in shots if "flux" in s},
            "axis_check": axis_report,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not blender_exe.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender_exe}. Configure 'blender' in config/paths.local.json.")

    out_dir = args.out_dir.resolve()
    if args.engine == "cycles_cpu":
        render_scene(args, cfg, spec, spec_path, axis_report, blender_exe, out_dir)
        return

    # EEVEE and Cycles GPU are also available from this standalone entry point.
    from config_loader import load_gpu_lease_tools
    from gpu_guard import AlreadyComplete, acquire_when_idle
    from h3_preflight import sha256

    def inputs():
        return {"spec": sha256(spec_path), "library": sha256(library) if library else None,
                "shots": [s["id"] for s in shots], "engine": args.engine,
                "samples": args.samples, "size": [args.width, args.height]}

    request = inputs()
    receipt = out_dir / "blender-gpu.json"
    report_path = out_dir / "blender_render_report.json"
    outputs = [report_path, out_dir / "floorplan_overhead.png", out_dir / "axis_check.json",
               out_dir / f"{spec.get('scene_id', 'scene')}.blend"]
    channels = ["whitebox", "depth"] + ["mask_" + aid for aid in spec.get("mask_actors", [])]
    outputs.extend(out_dir / f"{sid}_{tag}_{channel}.png" for sid, tags in indices.items()
                   for tag in tags for channel in channels)

    def complete():
        if inputs() != request:
            raise ValueError("Previs input changed while waiting")
        if not receipt.is_file():
            return False
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved["request"] != request or saved["outputs"] != {p.name: sha256(p) for p in outputs}:
            raise ValueError("Previs inputs or outputs changed. Use a fresh directory.")
        return True

    factory, _, _, _ = load_gpu_lease_tools(cfg)
    port = cfg["ports"]["comfyui"]
    lease = factory("h3_quality", port=port, purpose="blender-previs")
    try:
        record = acquire_when_idle(lease, cfg, port, complete=complete)
    except AlreadyComplete:
        print(json.dumps({"skipped": True, "report": str(report_path)}))
        return
    try:
        if any(p.exists() for p in outputs):
            raise FileExistsError("Previs output already exists. Use a fresh directory.")
        render_scene(args, cfg, spec, spec_path, axis_report, blender_exe, out_dir)
        if inputs() != request:
            raise ValueError("Previs input changed during rendering")
        payload = {"lease": record, "request": request, "outputs": {p.name: sha256(p) for p in outputs}}
        pending = receipt.with_suffix(".tmp")
        pending.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        pending.replace(receipt)
    finally:
        if not lease.release():
            raise RuntimeError("Check Blender GPU lease before retrying")


def render_scene(args, cfg, spec, spec_path, axis_report, blender_exe, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "axis_check.json").write_text(json.dumps(axis_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    floorplan_png = out_dir / "floorplan_overhead.png"
    draw_overhead_floorplan(spec, axis_report, floorplan_png, Path(cfg["font"]))

    worker = SCRIPT_DIR / "blender_previs_worker.py"
    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--python-exit-code", "1",
        "--python", str(worker),
        "--",
        "--spec", str(spec_path),
        "--out-dir", str(out_dir),
        "--engine", args.engine,
        "--samples", str(args.samples),
        "--width", str(args.width),
        "--height", str(args.height),
    ]
    if args.only:
        cmd.extend(["--only", *args.only])

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=FLAGS)
    (out_dir / "blender.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
    if res.returncode != 0:
        raise RuntimeError(f"Blender previs failed ({res.returncode}):\n{(res.stdout + res.stderr)[-4000:]}")

    report = json.loads((out_dir / "blender_render_report.json").read_text(encoding="utf-8"))
    report["floorplan_overhead"] = str(floorplan_png)
    report["axis_check"] = axis_report
    (out_dir / "blender_render_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
