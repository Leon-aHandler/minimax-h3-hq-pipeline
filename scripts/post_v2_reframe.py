"""P2.2 Face/subject-guided smooth reframing and multi-variant batch composition.

Guides horizontal-to-vertical (16:9 -> 9:16), square (1:1), 4:5, or scope reframing using
P0.2 YuNet face tracks (with OpenCV gradient-saliency subject fallback):
  - Continuous smooth camera crop trajectory (bidirectional Gaussian + velocity clamp)
  - Preserves headroom and gaze/look-space direction
  - Multi-face / lost-target safety: automatically switches to safe wide framing (`wide_safe_pad`)
    whenever multiple competing faces exceed the narrow crop width or the subject is lost,
    so faces are NEVER sliced off.
  - Supports multi-variant batch delivery reusing a single shared V2 analysis pass.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

import post_edit
from post_v2_media import (
    FPS,
    SAMPLE_RATE,
    decode_audio_pyav,
    encode_bt709_mp4_pyav,
    load_opencv,
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _even(val: float, lo: int = 16) -> int:
    return max(lo, int(round(val / 2.0)) * 2)


def _estimate_saliency_center(frame_rgb: np.ndarray, cv2) -> tuple[float, float, float]:
    """Return (cx_px, cy_px, horizontal_spread_ratio) using gradient energy centroid."""
    h, w = frame_rgb.shape[:2]
    scale = min(1.0, 240.0 / float(max(h, w)))
    sw, sh = max(24, int(round(w * scale))), max(24, int(round(h * scale)))
    gray = cv2.resize(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    # Gentle center-upper prior (typical composition bias)
    yy, xx = np.indices((sh, sw), dtype=np.float32)
    prior = np.exp(-0.5 * (((xx / sw - 0.5) / 0.42) ** 2 + ((yy / sh - 0.42) / 0.42) ** 2))
    wt = np.maximum(0.0, mag - float(np.percentile(mag, 55))) * prior
    total = float(wt.sum())
    if total <= 1e-6:
        return w * 0.5, h * 0.45, 1.0
    cx = float((wt * xx).sum() / total) * (w / float(sw))
    cy = float((wt * yy).sum() / total) * (h / float(sh))
    # Horizontal standard deviation normalized by frame width
    var_x = float((wt * ((xx * (w / float(sw)) - cx) ** 2)).sum() / total)
    spread = math.sqrt(max(0.0, var_x)) * 3.0 / float(max(1, w))
    return cx, cy, min(1.0, spread)


def compute_reframe_plan(
    frames_rgb: list[np.ndarray],
    *,
    target_width: int,
    target_height: int,
    face_analysis: dict[str, Any] | None = None,
    max_pan_frac_per_frame: float = 0.014,
) -> dict[str, Any]:
    """Compute per-frame smooth crop trajectory or safe wide fallback for a clip."""
    if not frames_rgb:
        raise ValueError("Cannot compute reframe plan on empty frames")
    src_h, src_w = frames_rgb[0].shape[:2]
    n = len(frames_rgb)
    src_ar = src_w / float(max(1, src_h))
    dst_ar = target_width / float(max(1, target_height))

    # Already matches aspect within 3% -> zero reframe needed
    if min(src_ar / dst_ar, dst_ar / src_ar) >= 0.97:
        return {
            "mode": "passthrough",
            "applied": False,
            "reason": "aspect_ratio_already_matches",
            "src_size": [src_w, src_h],
            "target_size": [target_width, target_height],
            "crop_size": [src_w, src_h],
            "trajectory": None,
            "wide_safe_fallback": False,
        }

    # Horizontal -> narrower (e.g. 16:9 -> 9:16, 4:5, 1:1)
    if src_ar > dst_ar:
        crop_h = src_h - (src_h % 2)
        crop_w = min(src_w - (src_w % 2), _even(crop_h * dst_ar))
        track = (face_analysis or {}).get("track") or [None] * n
        all_dets = (face_analysis or {}).get("all_detections") or [[] for _ in range(n)]

        # Check multi-face span safety: if >= 2 faces sit wider than 85% of crop_w across >= 20% of frames -> wide safe!
        multi_wide_frames = 0
        det_frames = 0
        for dets in all_dets:
            if not dets:
                continue
            det_frames += 1
            if len(dets) >= 2:
                significant = [d for d in dets if d["area"] >= 0.35 * dets[0]["area"]]
                if len(significant) >= 2:
                    min_x = min(d["bbox"][0] for d in significant)
                    max_x = max(d["bbox"][0] + d["bbox"][2] for d in significant)
                    if (max_x - min_x) > crop_w * 0.85:
                        multi_wide_frames += 1

        if det_frames > 0 and (multi_wide_frames / float(det_frames)) >= 0.20:
            return {
                "mode": "wide_safe_pad",
                "applied": True,
                "reason": "multi_face_exceeds_crop_width_preserve_full_frame",
                "src_size": [src_w, src_h],
                "target_size": [target_width, target_height],
                "crop_size": [src_w, src_h],
                "trajectory": None,
                "wide_safe_fallback": True,
                "fit_override": "pad",
            }

        cv2 = load_opencv()
        raw_cx = np.empty(n, dtype=np.float64)
        raw_cy = np.full(n, src_h * 0.5, dtype=np.float64)
        face_hits = 0
        sal_spreads: list[float] = []

        for i in range(n):
            tr = track[i] if i < len(track) else None
            if tr is not None and float(tr.get("confidence", 0.0)) >= 0.62:
                face_hits += 1
                bx, by, bw, bh = tr["bbox"]
                fcx = bx + 0.5 * bw
                # Gaze lead: give natural look-room in gaze direction while keeping entire face inside crop
                gaze = float(tr.get("gaze_x_bias", 0.0))
                lead_px = _clamp(gaze * crop_w * 0.12, -crop_w * 0.14, crop_w * 0.14)
                desired_cx = fcx + lead_px
                # Guarantee face bbox stays comfortably inside [margin, crop_w - margin]
                half_w = crop_w * 0.5
                min_cx_for_face = (bx + bw + bw * 0.18) - half_w
                max_cx_for_face = (bx - bw * 0.18) + half_w
                if min_cx_for_face <= max_cx_for_face:
                    desired_cx = _clamp(desired_cx, min_cx_for_face, max_cx_for_face)
                raw_cx[i] = _clamp(desired_cx, half_w, src_w - half_w)
            else:
                sx, sy, spread = _estimate_saliency_center(frames_rgb[i], cv2)
                sal_spreads.append(spread)
                half_w = crop_w * 0.5
                raw_cx[i] = _clamp(sx, half_w, src_w - half_w)
                raw_cy[i] = sy

        face_ratio = face_hits / float(max(1, n))
        # Lost-target guard: if face disappeared mid-shot (> 50% missing after having a face) or scene has wide diffuse saliency
        if (0.0 < face_ratio < 0.30) or (face_ratio == 0.0 and sal_spreads and float(np.median(sal_spreads)) > 0.78):
            return {
                "mode": "wide_safe_pad",
                "applied": True,
                "reason": "target_lost_or_diffuse_wide_scene_preserve_full_frame",
                "src_size": [src_w, src_h],
                "target_size": [target_width, target_height],
                "crop_size": [src_w, src_h],
                "trajectory": None,
                "wide_safe_fallback": True,
                "fit_override": "pad",
            }

        # Smooth camera trajectory: wide Gaussian + velocity clamp + final gentle polish
        sigma = min(8.0, max(2.5, n / 8.0))
        sm_cx = gaussian_filter1d(raw_cx, sigma=sigma, mode="nearest")
        max_step = max(1.5, crop_w * float(max_pan_frac_per_frame))
        clamped = np.empty_like(sm_cx)
        clamped[0] = sm_cx[0]
        for i in range(1, n):
            delta = _clamp(sm_cx[i] - clamped[i - 1], -max_step, max_step)
            clamped[i] = _clamp(clamped[i - 1] + delta, crop_w * 0.5, src_w - crop_w * 0.5)
        sm_cx = gaussian_filter1d(clamped, sigma=max(1.5, sigma * 0.45), mode="nearest")

        x0_list = [int(round(_clamp(cx - crop_w * 0.5, 0.0, src_w - crop_w))) for cx in sm_cx]
        y0_list = [0] * n
        pan_span_px = int(max(x0_list) - min(x0_list)) if x0_list else 0
        is_dynamic = pan_span_px >= 4
        mode = "dynamic_face_track" if face_ratio >= 0.30 else "dynamic_subject_track"

        return {
            "mode": mode if is_dynamic else f"static_{mode.split('_', 1)[1]}",
            "applied": True,
            "reason": None,
            "src_size": [src_w, src_h],
            "target_size": [target_width, target_height],
            "crop_size": [crop_w, crop_h],
            "x0_per_frame": x0_list,
            "y0_per_frame": y0_list,
            "pan_span_px": pan_span_px,
            "is_dynamic": is_dynamic,
            "face_track_coverage": round(face_ratio, 4),
            "wide_safe_fallback": False,
            "static_crop_box": [x0_list[len(x0_list) // 2], 0, crop_w, crop_h] if not is_dynamic else None,
        }

    # Vertical/narrow -> wider (e.g. 9:16 -> 16:9 / 1:1): headroom-preserving vertical window
    crop_w = src_w - (src_w % 2)
    crop_h = min(src_h - (src_h % 2), _even(crop_w / dst_ar))
    track = (face_analysis or {}).get("track") or [None] * n
    raw_y0 = np.full(n, max(0.0, (src_h - crop_h) * 0.35), dtype=np.float64)
    face_hits = 0
    for i in range(n):
        tr = track[i] if i < len(track) else None
        if tr is not None and float(tr.get("confidence", 0.0)) >= 0.62:
            face_hits += 1
            bx, by, bw, bh = tr["bbox"]
            eyeline_px = float(tr["eyeline_y_ratio"]) * src_h
            # Place eyeline near 32% from top of crop while never cutting off top of head
            desired_y0 = eyeline_px - 0.32 * crop_h
            max_y0_for_head = max(0.0, by - 0.06 * crop_h)
            desired_y0 = min(desired_y0, max_y0_for_head)
            raw_y0[i] = _clamp(desired_y0, 0.0, src_h - crop_h)

    sigma = min(8.0, max(2.5, n / 8.0))
    sm_y0 = gaussian_filter1d(raw_y0, sigma=sigma, mode="nearest")
    y0_list = [int(round(_clamp(y, 0.0, src_h - crop_h))) for y in sm_y0]
    x0_list = [0] * n
    pan_span_px = int(max(y0_list) - min(y0_list)) if y0_list else 0
    is_dynamic = pan_span_px >= 4
    return {
        "mode": "dynamic_vertical_reframe" if is_dynamic else "static_vertical_reframe",
        "applied": True,
        "reason": None,
        "src_size": [src_w, src_h],
        "target_size": [target_width, target_height],
        "crop_size": [crop_w, crop_h],
        "x0_per_frame": x0_list,
        "y0_per_frame": y0_list,
        "pan_span_px": pan_span_px,
        "is_dynamic": is_dynamic,
        "face_track_coverage": round(face_hits / float(max(1, n)), 4),
        "wide_safe_fallback": False,
        "static_crop_box": [0, y0_list[len(y0_list) // 2], crop_w, crop_h] if not is_dynamic else None,
    }


def render_reframed_clip(
    frames_rgb: list[np.ndarray],
    reframe_plan: dict[str, Any],
    out_path: Path,
    *,
    audio_source_path: Path | None = None,
    in_s: float = 0.0,
    out_s: float | None = None,
    fps: int = FPS,
) -> tuple[list[np.ndarray], Path]:
    """Apply per-frame smooth reframe crop + Lanczos scale and write relinkable CFR BT.709 MP4."""
    tw, th = [int(v) for v in reframe_plan["target_size"]]
    cw, ch = [int(v) for v in reframe_plan["crop_size"]]
    x0s = reframe_plan["x0_per_frame"]
    y0s = reframe_plan["y0_per_frame"]

    reframed_frames: list[np.ndarray] = []
    for i, frame in enumerate(frames_rgb):
        x0 = x0s[i]
        y0 = y0s[i]
        patch = frame[y0:y0 + ch, x0:x0 + cw]
        if patch.shape[1] != tw or patch.shape[0] != th:
            patch = np.asarray(
                Image.fromarray(patch, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
        reframed_frames.append(patch)

    audio_pcm = None
    if audio_source_path is not None and audio_source_path.is_file():
        pcm = decode_audio_pyav(audio_source_path, sample_rate=SAMPLE_RATE, channels=2, start_s=in_s, end_s=out_s)
        if pcm.size > 0:
            audio_pcm = pcm

    encode_bt709_mp4_pyav(
        reframed_frames,
        out_path,
        width=tw,
        height=th,
        fps=fps,
        audio_pcm=audio_pcm,
        audio_sample_rate=SAMPLE_RATE,
        crf=14,
        preset="fast",
    )
    return reframed_frames, out_path


def resolve_variant_specs(edl: dict[str, Any], v2_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build normalized primary + extra variant delivery specifications."""
    pw, ph, par, plb = post_edit.resolve_dimensions(edl)
    specs: list[dict[str, Any]] = [
        {
            "name": "primary",
            "is_primary": True,
            "aspect_ratio": par,
            "width": pw,
            "height": ph,
            "letterbox_bar_px": plb,
            "subtitle_style": (edl.get("post") or {}).get("subtitle_style"),
            "title": None,
        }
    ]
    for raw_v in (v2_cfg.get("variants") or []):
        v_edl = {
            **{k: v for k, v in edl.items() if k not in ("width", "height", "aspect_ratio")},
            "aspect_ratio": raw_v.get("aspect_ratio", "9:16"),
        }
        if raw_v.get("width") is not None:
            v_edl["width"] = int(raw_v["width"])
        if raw_v.get("height") is not None:
            v_edl["height"] = int(raw_v["height"])
        vw, vh, var, vlb = post_edit.resolve_dimensions(v_edl)
        specs.append({
            "name": str(raw_v["name"]).strip(),
            "is_primary": False,
            "aspect_ratio": var,
            "width": vw,
            "height": vh,
            "letterbox_bar_px": vlb,
            "subtitle_style": raw_v.get("subtitle_style"),
            "title": raw_v.get("title"),
            "subtitle": raw_v.get("subtitle"),
            "reframe_mode": str(raw_v.get("reframe", "auto")),
        })
    return specs
