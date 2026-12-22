"""Propagate hand-corrected full-frame masks on the CPU using Farneback optical flow."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .composite_layers import decode, inspect_video, integer, mask_plane, read_rgba
    from .config_loader import load_config, resolve_repo_path
else:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from composite_layers import decode, inspect_video, integer, mask_plane, read_rgba
    from config_loader import load_config, resolve_repo_path


def opencv(deps=None):
    cfg = load_config()
    path = deps or cfg.get("opencv_deps")
    if not path and cfg.get("drama_studio_root"):
        path = Path(cfg["drama_studio_root"]).parent / "Continuity-QA" / "deps"
    if path:
        root = resolve_repo_path(path)
        if (root / "cv2").is_dir() and str(root) not in sys.path:
            sys.path.append(str(root))
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV missing. Set --opencv-deps to the directory containing cv2.") from exc
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(2)
    return cv2


def load_anchors(spec: Path, video):
    data = json.loads(spec.read_text(encoding="utf-8-sig"))
    if (not isinstance(data, dict) or set(data) != {"anchors"}
            or not isinstance(data["anchors"], list) or not data["anchors"]):
        raise ValueError("Expected a nonempty anchors list")
    anchors = {}
    for item in data["anchors"]:
        if not isinstance(item, dict):
            raise ValueError("Each anchor is an object")
        idx = integer(item.get("frame"), "frame")
        if idx in anchors or idx >= video.frames:
            raise ValueError(f"Duplicate or out-of-range anchor at {idx}")
        if set(item) in ({"frame", "mask"}, {"frame", "mask", "mask_channel"}):
            mask = mask_plane(read_rgba(spec.parent / item["mask"], video.size),
                              item.get("mask_channel", "luma"))
        elif set(item) == {"frame", "polygon"}:
            points = item["polygon"]
            if not isinstance(points, list) or len(points) < 3:
                raise ValueError("Expected at least three polygon vertices")
            for pt in points:
                if (not isinstance(pt, list) or len(pt) != 2
                        or not all(type(v) is int and 0 <= v < d for v, d in zip(pt, video.size))):
                    raise ValueError(f"Invalid polygon vertex {pt}")
            im = Image.new("L", video.size)
            ImageDraw.Draw(im).polygon([tuple(pt) for pt in points], fill=255)
            mask = np.asarray(im)
        else:
            raise ValueError("Specify frame with either polygon or mask and optional mask_channel")
        anchors[idx] = mask
    return anchors


def propagate(cv, video, source, anchors, directory, cache, max_edge):
    w, h = video.size
    scale = min(1, max_edge / max(w, h))
    small = (max(1, round(w * scale)), max(1, round(h * scale)))
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    first = min(anchors)
    rows = []
    # Show both supplied anchors and in-between propagation on a small review sheet.
    marks = sorted(set(np.linspace(0, video.frames - 1, 8, dtype=int)) | set(anchors))
    if len(marks) > 24:
        marks = [marks[i] for i in np.linspace(0, len(marks) - 1, 24, dtype=int)]
    cols = min(4, len(marks))
    tw = max(1, round(min(320, 270 * w / h)))
    th = max(1, round(tw * h / w))
    sheet = Image.new("RGB", (cols * tw, math.ceil(len(marks) / cols) * (th + 22)), "#121922")
    pen = ImageDraw.Draw(sheet)

    def save(i, mask, gray, prev_area=None, delta=None):
        pixels = np.rint(mask).clip(0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(directory / f"{i:06d}.png", compress_level=2)
        if i in marks:
            row, col = divmod(marks.index(i), cols)
            x, y = col * tw, row * (th + 22)
            tile = Image.fromarray(gray).resize((tw, th)).convert("RGB")
            matte = Image.fromarray(pixels).resize((tw, th)).point(lambda a: a * .48)
            tile.paste((0, 225, 185), (0, 0, tw, th), matte)
            sheet.paste(tile, (x, y))
            label = "anchor" if i in anchors else "flow"
            pen.text((x+3, y+th+3), f"F{i}  {label}", fill="white")
        area = float(pixels.mean() / 255)
        cues = []
        if i not in anchors:
            if delta > 35:
                cues.append("large_frame_change")
            if area == 0 or abs(area - prev_area) > prev_area * .25:
                cues.append("check_area")
        rows.append(dict(frame=i, anchor=i in anchors, coverage=round(area, 6), cues=cues))
        return area

    def warp(previous, current, mask):
        # remap samples the preceding mask at positions in the new frame.
        flow = cv.calcOpticalFlowFarneback(current, previous, None, .5, 4, 25, 4, 7, 1.5, 0)
        flow = cv.resize(flow, (w, h), interpolation=cv.INTER_LINEAR)
        flow *= np.array([w / small[0], h / small[1]], dtype=np.float32)
        flow += grid
        return cv.remap(mask, flow, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT), float(
            cv.absdiff(previous, current).mean())

    # Cache reduced luma only before the first correction, never the full RGB movie.
    with decode(source, video, gray=True) as read:
        for i in range(video.frames):
            gray = cv.resize(read(), small, interpolation=cv.INTER_AREA)
            if i < first:
                Image.fromarray(gray).save(cache / f"{i}.png", compress_level=1)
                continue
            if i in anchors:
                mask = anchors[i].astype(np.float32)
                area = save(i, mask, gray)
                if i == first:
                    origin = gray
            else:
                mask, delta = warp(previous, gray, mask)
                area = save(i, mask, gray, area, delta)
            previous = gray
    previous = origin
    mask = anchors[first].astype(np.float32)
    area = float(mask.mean() / 255)
    for i in range(first - 1, -1, -1):
        with Image.open(cache / f"{i}.png") as image:
            gray = np.asarray(image)
        mask, delta = warp(previous, gray, mask)
        area = save(i, mask, gray, area, delta)
        previous = gray
    sheet.save(directory / "track-preview.jpg", quality=93)
    return sorted(rows, key=lambda row: row["frame"])


def track(source: Path, spec: Path, output_dir: Path, max_edge=720, opencv_deps=None):
    if os.path.lexists(output_dir):
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    if integer(max_edge, "max_edge") < 32:
        raise ValueError("max_edge must be at least 32")
    cv = opencv(opencv_deps)
    video = inspect_video(source.resolve(strict=True))
    anchors = load_anchors(spec, video)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        directory = Path(tmp) / "masks"
        directory.mkdir()
        rows = propagate(cv, video, source, anchors, directory, Path(tmp), max_edge)
        result = dict(source=str(source.resolve()), anchor_spec=str(spec.resolve()),
                      size=list(video.size), fps=str(video.fps), frames=video.frames,
                      method="Farneback CPU", opencv=cv.__version__, max_edge=max_edge,
                      pattern="%06d.png", white="foreground", anchor_frames=sorted(anchors),
                      preview="track-preview.jpg",
                      review_frames=[row["frame"] for row in rows if row["cues"]],
                      samples=rows, human_review_required=True)
        (directory / "track.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
        if os.path.lexists(output_dir):
            raise FileExistsError(f"Refusing to overwrite {output_dir}")
        directory.rename(output_dir)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-edge", type=int, default=720)
    parser.add_argument("--opencv-deps", type=Path)
    args = parser.parse_args()
    try:
        result = track(args.input, args.anchors, args.output_dir, args.max_edge, args.opencv_deps)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, ZeroDivisionError) as exc:
        parser.error(str(exc))
    print(f"{result['frames']} masks, {len(result['review_frames'])} review cues: {args.output_dir}")


if __name__ == "__main__":
    main()
