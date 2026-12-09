"""Host CLI for headless Blender 3D whitebox previs, 180-degree axis checking, and overhead floorplan rendering."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_binary

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def check_180_axis(spec: dict) -> dict:
    """Verify whether all cameras in the scene stay on the same side of the primary 180-degree line of action."""
    pair = spec.get("axis_pair")
    actors_by_id = {a["id"]: a for a in spec.get("actors", [])}
    if not pair or len(pair) != 2 or pair[0] not in actors_by_id or pair[1] not in actors_by_id:
        return {"checked": False, "reason": "No valid two-actor axis_pair specified in scene spec"}

    a0 = actors_by_id[pair[0]]["location"]
    b0 = actors_by_id[pair[1]]["location"]
    ax, ay = float(a0[0]), float(a0[1])
    bx, by = float(b0[0]), float(b0[1])
    dx, dy = bx - ax, by - ay

    sides = []
    for shot in spec.get("shots", []):
        for tag, key in (("start", "camera"), ("end", "end_camera")):
            cam = shot.get(key)
            if not cam:
                continue
            cx, cy = float(cam["location"][0]), float(cam["location"][1])
            cross = dx * (cy - ay) - dy * (cx - ax)
            side = "LEFT" if cross > 1e-3 else ("RIGHT" if cross < -1e-3 else "ON_AXIS")
            sides.append({"shot": f"{shot['id']}:{tag}", "camera_xy": [round(cx, 2), round(cy, 2)], "cross": round(cross, 3), "side": side})

    non_axis = {s["side"] for s in sides if s["side"] != "ON_AXIS"}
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
        pts.extend([(x - sz[0] * 0.5, y - sz[1] * 0.5), (x + sz[0] * 0.5, y + sz[1] * 0.5)])
    for a in spec.get("actors", []):
        pts.append((float(a["location"][0]), float(a["location"][1])))
    for sh in spec.get("shots", []):
        for key in ("camera", "end_camera"):
            if sh.get(key):
                pts.append((float(sh[key]["location"][0]), float(sh[key]["location"][1])))
                pts.append((float(sh[key]["target"][0]), float(sh[key]["target"][1])))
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

    # Draw 180-degree Line of Action
    actors_by_id = {a["id"]: a for a in spec.get("actors", [])}
    pair = spec.get("axis_pair")
    if pair and len(pair) == 2 and pair[0] in actors_by_id and pair[1] in actors_by_id:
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
    for a in spec.get("actors", []):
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
    for idx, sh in enumerate(spec.get("shots", [])):
        col = cam_colors[idx % len(cam_colors)]
        for tag, key in (("start", "camera"), ("end", "end_camera")):
            cam = sh.get(key)
            if not cam:
                continue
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
            y_off = -24 if tag == "end" else (14 if idx % 2 == 1 else -10)
            draw.text((cpx[0] + 12, cpx[1] + y_off), f"{sh['id']}:{tag} {int(focal)}mm (H={cz:.2f}m)", font=sfont, fill=col)
        if sh.get("end_camera"):
            p0 = to_px(sh["camera"]["location"][0], sh["camera"]["location"][1])
            p1 = to_px(sh["end_camera"]["location"][0], sh["end_camera"]["location"][1])
            draw.line([p0, p1], fill="#ffffff", width=2)

    # Header bar
    status_txt = "180° 轴线校验: PASS (未越轴)" if axis_report.get("axis_ok", True) else "180° 轴线校验: WARNING (检测到越轴!)"
    status_col = "#65f092" if axis_report.get("axis_ok", True) else "#ff6b6b"
    draw.text((28, 18), f"Blender 3D 导演俯视站位与机位图 — {spec.get('title', spec.get('scene_id', 'Scene'))}", font=hfont, fill="#f8f9fc")
    draw.text((28, 54), f"红虚线 = 180° 关系轴线 | 网格 = 1.0m × 1.0m | {status_txt}", font=lfont, fill=status_col)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def main():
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
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    blender_exe = resolve_binary(cfg.get("blender", "blender"), "blender")
    axis_report = check_180_axis(spec)

    if args.dry_run:
        payload = {
            "dry_run": True,
            "blender_exe": str(blender_exe),
            "blender_exists": blender_exe.is_file(),
            "spec": str(spec_path),
            "shots": [s["id"] for s in spec.get("shots", []) if not args.only or s["id"] in set(args.only)],
            "axis_check": axis_report,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not blender_exe.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender_exe}. Configure 'blender' in config/paths.local.json.")

    out_dir = args.out_dir.resolve()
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
