"""P1.3 Per-clip mask tracking, linear-light layer compositing, and small-region repair.

Integrates existing CPU modules `scripts/mask_track.py`, `scripts/composite_layers.py`,
and `scripts/mask_repair.py`:
  - Automatically conforms Flow hybrid-tag clips (`smpte170m / iec61966-2-1`) to canonical
    CFR BT.709 TV BEFORE invoking mask tracking / compositing.
  - Supports per-clip anchor tracking (`anchors`), layered glow/shadow/mist/overlay/holdout/match
    compositing, and bounded Telea small-region repair (`inpaint`).
  - Surfaces suspect drift frames (`track.json["review_frames"]`) and repair review frames
    (`repairs[*]["review_frames"]`) into `v2_report.json` + copies preview sheets to `v2_evidence/`.
  - Safely fails/rolls back a single clip if mask constraints (e.g. >5% repair area) are violated.
"""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

import composite_layers
import mask_track
from post_v2_media import (
    FPS,
    conform_clip_bt709_once,
    decode_audio_pyav,
    decode_clip_rgb_frames,
    encode_bt709_mp4_pyav,
    feature_dict,
    get_ffmpeg_bins,
    load_opencv,
    probe_media_pyav,
    write_json,
)


def _resolve_clip_mask_spec(clip: dict[str, Any], v2_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve optional per-clip mask/layer specification from clip fields or v2.masks map."""
    m_cfg = feature_dict(v2_cfg, "masks")
    if not m_cfg.get("enabled", True):
        return None
    cid = str(clip.get("id") or "")
    # Priority: explicit clip["masks"] / clip["v2_masks"] -> v2.masks.clips[cid] -> v2.masks[cid]
    spec = clip.get("masks") or clip.get("v2_masks")
    if spec is None and isinstance(m_cfg.get("clips"), dict):
        spec = m_cfg["clips"].get(cid)
    if spec is None and cid in m_cfg and isinstance(m_cfg[cid], dict):
        spec = m_cfg[cid]
    if spec is None and clip.get("layers"):
        spec = {"layers": clip["layers"]}
    if not isinstance(spec, dict):
        return None
    if spec.get("enabled") is False:
        return None
    if not (spec.get("anchors") or spec.get("layers")):
        return None
    return deepcopy(spec)


def _pyav_propagate_masks(
    frames_rgb: list[np.ndarray],
    anchors_spec_path: Path,
    out_dir: Path,
    max_edge: int = 720,
) -> dict[str, Any]:
    """Run exact mask_track Farneback CPU propagation on already-decoded BT.709 frames (PyAV bridge)."""
    cv = load_opencv()
    h, w = frames_rgb[0].shape[:2]
    video = composite_layers.Video((w, h), len(frames_rgb), Fraction(FPS), "bt709", "tv", False)
    anchors = mask_track.load_anchors(anchors_spec_path, video)

    out_dir.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, float(max_edge) / float(max(w, h)))
    small = (max(1, round(w * scale)), max(1, round(h * scale)))
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    first = min(anchors)
    rows: list[dict[str, Any]] = []

    marks = sorted(set(np.linspace(0, video.frames - 1, min(8, video.frames), dtype=int)) | set(anchors))
    if len(marks) > 24:
        marks = [marks[i] for i in np.linspace(0, len(marks) - 1, 24, dtype=int)]
    cols = min(4, max(1, len(marks)))
    tw = max(1, round(min(320, 270 * w / max(1, h))))
    th = max(1, round(tw * h / max(1, w)))
    sheet = Image.new("RGB", (cols * tw, math.ceil(len(marks) / cols) * (th + 22)), "#121922")
    pen = ImageDraw.Draw(sheet)

    grays = [
        cv.resize(cv.cvtColor(f, cv.COLOR_RGB2GRAY), small, interpolation=cv.INTER_AREA)
        for f in frames_rgb
    ]

    def _save(i: int, mask_arr: np.ndarray, gray: np.ndarray, prev_area: float | None = None, delta: float | None = None) -> float:
        pixels = np.rint(mask_arr).clip(0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(out_dir / f"{i:06d}.png", compress_level=2)
        if i in marks:
            row_i, col_i = divmod(marks.index(i), cols)
            x, y = col_i * tw, row_i * (th + 22)
            tile = Image.fromarray(gray).resize((tw, th)).convert("RGB")
            matte = Image.fromarray(pixels).resize((tw, th)).point(lambda a: a * 0.48)
            tile.paste((0, 225, 185), (0, 0, tw, th), matte)
            sheet.paste(tile, (x, y))
            label = "anchor" if i in anchors else "flow"
            pen.text((x + 3, y + th + 3), f"F{i}  {label}", fill="white")
        area = float(pixels.mean() / 255.0)
        cues: list[str] = []
        if i not in anchors and prev_area is not None and delta is not None:
            if delta > 35.0:
                cues.append("large_frame_change")
            if area == 0.0 or abs(area - prev_area) > prev_area * 0.25:
                cues.append("check_area")
        rows.append({"frame": i, "anchor": i in anchors, "coverage": round(area, 6), "cues": cues})
        return area

    def _warp(prev_g: np.ndarray, cur_g: np.ndarray, mask_arr: np.ndarray) -> tuple[np.ndarray, float]:
        flow = cv.calcOpticalFlowFarneback(cur_g, prev_g, None, 0.5, 4, 25, 4, 7, 1.5, 0)
        flow = cv.resize(flow, (w, h), interpolation=cv.INTER_LINEAR)
        flow *= np.array([w / float(small[0]), h / float(small[1])], dtype=np.float32)
        flow += grid
        warped = cv.remap(mask_arr, flow, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
        return warped, float(cv.absdiff(prev_g, cur_g).mean())

    # Forward from first anchor
    mask_cur = anchors[first].astype(np.float32)
    area = _save(first, mask_cur, grays[first])
    prev_g = grays[first]
    for i in range(first + 1, video.frames):
        if i in anchors:
            mask_cur = anchors[i].astype(np.float32)
            area = _save(i, mask_cur, grays[i])
        else:
            mask_cur, delta = _warp(prev_g, grays[i], mask_cur)
            area = _save(i, mask_cur, grays[i], area, delta)
        prev_g = grays[i]

    # Backward before first anchor
    mask_cur = anchors[first].astype(np.float32)
    area = float(mask_cur.mean() / 255.0)
    prev_g = grays[first]
    for i in range(first - 1, -1, -1):
        mask_cur, delta = _warp(prev_g, grays[i], mask_cur)
        area = _save(i, mask_cur, grays[i], area, delta)
        prev_g = grays[i]

    sheet.save(out_dir / "track-preview.jpg", quality=93)
    rows.sort(key=lambda r: r["frame"])
    result = {
        "size": [w, h],
        "fps": str(video.fps),
        "frames": video.frames,
        "method": "Farneback CPU",
        "opencv": cv.__version__,
        "max_edge": max_edge,
        "pattern": "%06d.png",
        "white": "foreground",
        "anchor_frames": sorted(anchors),
        "preview": "track-preview.jpg",
        "review_frames": [r["frame"] for r in rows if r["cues"]],
        "samples": rows,
        "human_review_required": True,
    }
    write_json(out_dir / "track.json", result)
    return result


def _pyav_composite_layers(
    frames_rgb: list[np.ndarray],
    layers: list[dict[str, Any]],
    root_dir: Path,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Run exact composite_layers.make_layer + mask_repair.SmallRepair on decoded BT.709 frames."""
    h, w = frames_rgb[0].shape[:2]
    video = composite_layers.Video((w, h), len(frames_rgb), Fraction(FPS), "bt709", "tv", False)
    linear, coded = composite_layers.transfer_tables(video.transfer)
    out_frames: list[np.ndarray] = []
    with ExitStack() as stack:
        effects = [composite_layers.make_layer(stack, item, root_dir, video) for item in layers]
        for i, frame_u8 in enumerate(frames_rgb):
            original = linear[frame_u8]
            canvas = original.copy()
            for apply_fn in effects:
                apply_fn(i, canvas, original)
            values = np.rint(canvas.clip(0.0, 1.0, out=canvas) * 65535.0).astype(np.uint16)
            out_frames.append(coded[values].copy())
        repairs = [
            {"layer_index": idx, **eff.repair_stats}
            for idx, eff in enumerate(effects)
            if hasattr(eff, "repair_stats")
        ]
    return out_frames, repairs


def _prepare_spec_file(
    raw_spec: Any,
    *,
    root_key: str,
    base_dir: Path,
    tmp_dir: Path,
    tracked_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Normalize either a JSON file path or an inline dict/list spec into a JSON path + asset root."""
    if isinstance(raw_spec, (str, Path)):
        p = Path(raw_spec)
        p = p if p.is_absolute() else (base_dir / p)
        p = p.resolve(strict=True)
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        spec_root = p.parent
    elif isinstance(raw_spec, dict):
        data = deepcopy(raw_spec)
        spec_root = base_dir
    elif isinstance(raw_spec, list):
        data = {root_key: deepcopy(raw_spec)}
        spec_root = base_dir
    else:
        raise ValueError(f"Invalid {root_key} spec: {raw_spec!r}")

    # Rewrite relative asset paths to absolute and expand $tracked_masks placeholder
    items = data.get(root_key)
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            for field in ("mask", "source"):
                val = item.get(field)
                if not isinstance(val, str):
                    continue
                if val.strip() in ("$tracked_masks", "${tracked_masks}"):
                    if tracked_dir is None:
                        raise ValueError(f"{field} references $tracked_masks but no anchors were tracked")
                    item[field] = str((tracked_dir / "%06d.png").resolve())
                else:
                    vp = Path(val)
                    if not vp.is_absolute():
                        item[field] = str((spec_root / vp).resolve())

    out_json = tmp_dir / f"{root_key}_resolved.json"
    write_json(out_json, data)
    return out_json, spec_root


def process_clip_masks(
    clip: dict[str, Any],
    frames_rgb: list[np.ndarray],
    v2_cfg: dict[str, Any],
    *,
    base_dir: Path,
    work_dir: Path,
    evidence_dir: Path,
    source_color_info: dict[str, Any] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Run P1.3 mask tracking, compositing, and small repair on one clip (with BT.709 pre-conform)."""
    cid = str(clip.get("id") or "S01")
    spec = _resolve_clip_mask_spec(clip, v2_cfg)
    if spec is None:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "no_mask_spec_for_clip",
            "pre_conformed_bt709": False,
            "review_frames": [],
            "failed": False,
        }

    src_is_bt709 = bool((source_color_info or {}).get("already_bt709_tv", True))
    pre_conformed = not src_is_bt709
    ff, fp = get_ffmpeg_bins()
    has_ffmpeg_cli = bool(ff and fp)

    work_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    clip_work = work_dir / f"mask_{cid}"
    clip_work.mkdir(parents=True, exist_ok=True)

    track_report: dict[str, Any] | None = None
    tracked_dir: Path | None = None
    preview_evidence: str | None = None
    repairs: list[dict[str, Any]] = []
    review_frames: set[int] = set()

    try:
        with TemporaryDirectory(prefix=f"v2mask-{cid}-", dir=clip_work) as tmp_str:
            tmp = Path(tmp_str)
            h, w = frames_rgb[0].shape[:2]

            # Prepare canonical BT.709 TV plate when calling native CLI modules (handles Flow hybrid tags!)
            plate_mp4: Path | None = None
            if has_ffmpeg_cli:
                plate_mp4 = tmp / f"{cid}_bt709_plate.mp4"
                encode_bt709_mp4_pyav(frames_rgb, plate_mp4, width=w, height=h, fps=FPS, audio_pcm=None, crf=12, preset="fast")

            # 1. Optional anchor mask tracking
            if spec.get("anchors"):
                anchors_json, _ = _prepare_spec_file(
                    spec["anchors"], root_key="anchors", base_dir=base_dir, tmp_dir=tmp
                )
                max_edge = int(spec.get("max_edge", 720))
                tracked_dir = clip_work / "tracked_masks"
                if tracked_dir.exists():
                    shutil.rmtree(tracked_dir)
                if has_ffmpeg_cli and plate_mp4 is not None:
                    track_report = mask_track.track(plate_mp4, anchors_json, tracked_dir, max_edge=max_edge)
                else:
                    track_report = _pyav_propagate_masks(frames_rgb, anchors_json, tracked_dir, max_edge=max_edge)

                for rf in track_report.get("review_frames") or []:
                    review_frames.add(int(rf))
                prev_jpg = tracked_dir / "track-preview.jpg"
                if prev_jpg.is_file():
                    dst_prev = evidence_dir / f"{cid}_mask_track_preview.jpg"
                    shutil.copy2(prev_jpg, dst_prev)
                    preview_evidence = str(dst_prev)

            # 2. Optional layer compositing & Telea small-region repair
            # Invoke composite_layers.make_layer + mask_repair.SmallRepair directly in linear light
            # (zero extra H.264 generation loss and exact frame count parity for all lengths).
            out_frames = frames_rgb
            layers_applied = False
            if spec.get("layers"):
                layers_json, _ = _prepare_spec_file(
                    spec["layers"],
                    root_key="layers",
                    base_dir=base_dir,
                    tmp_dir=tmp,
                    tracked_dir=tracked_dir,
                )
                layers_doc = json.loads(layers_json.read_text(encoding="utf-8-sig"))
                out_frames, repairs = _pyav_composite_layers(frames_rgb, layers_doc["layers"], layers_json.parent)
                layers_applied = True
                for rep in repairs:
                    for rf in rep.get("review_frames") or []:
                        review_frames.add(int(rf))

            return out_frames, {
                "applied": bool(layers_applied or track_report is not None),
                "skipped_reason": None if (layers_applied or track_report is not None) else "no_operations",
                "pre_conformed_bt709": pre_conformed,
                "backend": "mask_track+composite_layers_linear" if has_ffmpeg_cli else "mask_track_pyav+composite_layers_linear",
                "tracked_masks_dir": str(tracked_dir) if tracked_dir else None,
                "track_anchor_frames": track_report.get("anchor_frames") if track_report else [],
                "track_preview": preview_evidence,
                "layers_applied": layers_applied,
                "repairs": repairs,
                "review_frames": sorted(review_frames),
                "drift_review_required": bool(review_frames),
                "failed": False,
                "error": None,
            }
    except Exception as exc:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": f"mask_error_rolled_back: {exc}",
            "pre_conformed_bt709": pre_conformed,
            "review_frames": sorted(review_frames),
            "drift_review_required": True,
            "failed": True,
            "error": str(exc),
        }
