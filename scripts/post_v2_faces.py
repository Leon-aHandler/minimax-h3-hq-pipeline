"""P0.2 Face detection, temporal tracking, composition/identity risk, and local feathered tone match.

Reuses local Continuity-QA OpenCV YuNet + SFace models and Drama Studio composition rules
(eyeline safe band 25%-38%, headroom check, face-height shot scale, SFace identity drift).
Strictly forbids generative face repainting: local skin exposure/tone correction uses
frequency separation (low-pass adjustment + untouched high-pass skin pores/wrinkles) and
skips occluded, multi-face competing, or low-confidence shots rather than blindly editing.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from post_v2_media import (
    feature_dict,
    load_opencv,
    resolve_local_tool_paths,
)


def _shot_scale_from_ratio(height_ratio: float) -> str:
    """Drama Studio face-height shot scale classification."""
    for threshold, label in ((0.36, "ECU"), (0.22, "CU"), (0.13, "MCU"), (0.06, "MS")):
        if height_ratio >= threshold:
            return label
    return "WS"


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


class LocalFaceEngine:
    """CPU-only wrapper around Continuity-QA YuNet detector and SFace recognizer."""

    def __init__(self, score_threshold: float = 0.65, nms_threshold: float = 0.30):
        self.cv2 = load_opencv()
        tools = resolve_local_tool_paths()
        self.detector_path = tools["yunet_model"]
        self.recognizer_path = tools["sface_model"]
        if not self.detector_path.is_file():
            raise FileNotFoundError(f"YuNet model missing: {self.detector_path}")
        self.detector = self.cv2.FaceDetectorYN.create(
            str(self.detector_path),
            "",
            (320, 320),
            float(score_threshold),
            float(nms_threshold),
            5000,
            self.cv2.dnn.DNN_BACKEND_OPENCV,
            self.cv2.dnn.DNN_TARGET_CPU,
        )
        self.recognizer = None
        if self.recognizer_path.is_file():
            self.recognizer = self.cv2.FaceRecognizerSF.create(
                str(self.recognizer_path),
                "",
                self.cv2.dnn.DNN_BACKEND_OPENCV,
                self.cv2.dnn.DNN_TARGET_CPU,
            )

    def detect_rgb(self, rgb_u8: np.ndarray, *, max_edge: int = 960, compute_embedding: bool = True) -> list[dict[str, Any]]:
        """Detect all faces in an RGB24 uint8 frame and optionally extract normalized 128-d SFace vectors."""
        cv2 = self.cv2
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        scale = min(1.0, float(max_edge) / float(max(h, w)))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 0.999 else bgr
        sx = w / float(sw)
        sy = h / float(sh)

        self.detector.setInputSize((sw, sh))
        _, raw_faces = self.detector.detect(small)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[dict[str, Any]] = []
        for row in raw_faces:
            bx = float(row[0] * sx)
            by = float(row[1] * sy)
            bw = float(row[2] * sx)
            bh = float(row[3] * sy)
            conf = float(row[-1])
            if bw < 8 or bh < 8:
                continue
            # 5 YuNet landmarks: right_eye, left_eye, nose, right_mouth, left_mouth
            lms = [
                [float(row[4] * sx), float(row[5] * sy)],
                [float(row[6] * sx), float(row[7] * sy)],
                [float(row[8] * sx), float(row[9] * sy)],
                [float(row[10] * sx), float(row[11] * sy)],
                [float(row[12] * sx), float(row[13] * sy)],
            ]
            eyeline_y = 0.5 * (lms[0][1] + lms[1][1]) / float(h)
            headroom_ratio = max(0.0, by) / float(h)
            height_ratio = min(1.0, bh / float(h))
            # Gaze horizontal bias: nose relative to eye midpoint (positive => looking right)
            eye_mid_x = 0.5 * (lms[0][0] + lms[1][0])
            eye_span = max(4.0, abs(lms[1][0] - lms[0][0]))
            gaze_x_bias = _clamp((lms[2][0] - eye_mid_x) / eye_span, -1.0, 1.0)

            emb = None
            if compute_embedding and self.recognizer is not None:
                try:
                    aligned = self.recognizer.alignCrop(small, row)
                    vec = self.recognizer.feature(aligned).reshape(-1).astype(np.float64)
                    norm = float(np.linalg.norm(vec))
                    if len(vec) == 128 and norm > 1e-10 and np.isfinite(vec).all():
                        emb = vec / norm
                except Exception:
                    emb = None

            results.append({
                "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                "area": float(bw * bh),
                "confidence": round(conf, 4),
                "landmarks": [[round(p[0], 2), round(p[1], 2)] for p in lms],
                "eyeline_y_ratio": round(eyeline_y, 4),
                "eyeline_in_safe_band": 0.25 <= eyeline_y <= 0.38,
                "headroom_ratio": round(headroom_ratio, 4),
                "face_height_ratio": round(height_ratio, 4),
                "measured_shot_scale": _shot_scale_from_ratio(height_ratio),
                "gaze_x_bias": round(gaze_x_bias, 4),
                "embedding": emb,
            })

        results.sort(key=lambda d: d["area"], reverse=True)
        return results


def _iou(box_a: list[float], box_b: list[float]) -> float:
    ax0, ay0, aw, ah = box_a
    bx0, by0, bw, bh = box_b
    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax0 + aw, bx0 + bw)
    y1 = min(ay0 + ah, by0 + bh)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-6 else 0.0


def _skin_probability_mask(rgb_u8: np.ndarray, cv2) -> np.ndarray:
    """Soft YCrCb skin probability map [0..1] to protect hair/clothing/background."""
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    y_ch, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    # Broad natural skin chrominance envelope across diverse skin tones & warm/cool lighting
    cr_d = np.maximum(0.0, np.maximum(131.0 - cr, cr - 178.0)) / 14.0
    cb_d = np.maximum(0.0, np.maximum(74.0 - cb, cb - 130.0)) / 14.0
    y_gate = np.clip((y_ch - 22.0) / 28.0, 0.0, 1.0) * np.clip((248.0 - y_ch) / 24.0, 0.0, 1.0)
    prob = np.exp(-0.5 * (cr_d * cr_d + cb_d * cb_d)) * y_gate
    return prob.astype(np.float32)


def _build_feathered_face_mask(
    h: int,
    w: int,
    bbox: list[float],
    landmarks: list[list[float]],
    skin_prob: np.ndarray,
    cv2,
) -> tuple[np.ndarray, float]:
    """Build smooth feathered skin mask excluding eye/mouth detail zones; return (mask, valid_skin_ratio)."""
    bx, by, bw, bh = bbox
    cx = bx + 0.5 * bw
    cy = by + 0.52 * bh
    rx = max(4.0, 0.48 * bw)
    ry = max(4.0, 0.54 * bh)

    yy, xx = np.ogrid[:h, :w]
    ell = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    # Soft cosine roll-off outside 0.72 radius so mask boundary is completely invisible
    oval = np.clip((1.15 - ell) / 0.45, 0.0, 1.0).astype(np.float32)

    # Protect eye sockets & mouth interior so highlights/catchlights/teeth never shift unnaturally
    protect = np.ones((h, w), dtype=np.float32)
    if len(landmarks) >= 5:
        eye_r = max(3.0, 0.10 * bw)
        for ex, ey in (landmarks[0], landmarks[1]):
            d2 = ((xx - ex) / (eye_r * 1.35)) ** 2 + ((yy - ey) / (eye_r * 0.85)) ** 2
            protect *= np.clip((d2 - 0.55) / 0.65, 0.15, 1.0)
        mx = 0.5 * (landmarks[3][0] + landmarks[4][0])
        my = 0.5 * (landmarks[3][1] + landmarks[4][1])
        mr = max(3.0, 0.13 * bw)
        d2m = ((xx - mx) / (mr * 1.4)) ** 2 + ((yy - my) / (mr * 0.75)) ** 2
        protect *= np.clip((d2m - 0.50) / 0.65, 0.25, 1.0)

    core_bool = ell <= 0.80
    valid_skin_ratio = float(np.mean(skin_prob[core_bool] >= 0.35)) if np.any(core_bool) else 0.0

    raw_mask = oval * skin_prob * protect
    blur_k = max(5, int(round(max(bw, bh) * 0.10)) | 1)
    feathered = cv2.GaussianBlur(raw_mask, (blur_k, blur_k), 0.0)
    return np.clip(feathered, 0.0, 1.0).astype(np.float32), valid_skin_ratio


def _smooth_track_sequence(raw_track: list[dict[str, Any] | None], alpha: float = 0.35) -> list[dict[str, Any] | None]:
    """Interpolate short gaps (<= 3 frames) and bidirectionally EMA-smooth bbox & landmarks."""
    n = len(raw_track)
    filled: list[dict[str, Any] | None] = [dict(x) if x is not None else None for x in raw_track]

    # Interpolate tiny missed-detection gaps <= 3 frames
    i = 0
    while i < n:
        if filled[i] is not None:
            i += 1
            continue
        j = i
        while j < n and filled[j] is None:
            j += 1
        gap = j - i
        if 0 < gap <= 3 and i > 0 and j < n and filled[i - 1] is not None and filled[j] is not None:
            a = filled[i - 1]
            b = filled[j]
            assert a is not None and b is not None
            for k in range(gap):
                t = (k + 1) / float(gap + 1)
                bbox = [a["bbox"][d] * (1.0 - t) + b["bbox"][d] * t for d in range(4)]
                lms = [
                    [a["landmarks"][p][d] * (1.0 - t) + b["landmarks"][p][d] * t for d in range(2)]
                    for p in range(len(a["landmarks"]))
                ]
                filled[i + k] = {
                    **a,
                    "bbox": [round(v, 2) for v in bbox],
                    "landmarks": [[round(v, 2) for v in pt] for pt in lms],
                    "interpolated": True,
                }
        i = j

    # Forward + backward EMA smoothing on contiguous segments
    def _ema_pass(seq: list[dict[str, Any] | None], reverse: bool) -> list[dict[str, Any] | None]:
        out = [dict(x) if x is not None else None for x in seq]
        indices = range(n - 1, -1, -1) if reverse else range(n)
        prev_box = None
        prev_lms = None
        for idx in indices:
            cur = out[idx]
            if cur is None:
                prev_box = None
                prev_lms = None
                continue
            box = np.array(cur["bbox"], dtype=np.float64)
            lms = np.array(cur["landmarks"], dtype=np.float64)
            if prev_box is not None and _iou(prev_box.tolist(), box.tolist()) >= 0.15:
                box = alpha * box + (1.0 - alpha) * prev_box
                lms = alpha * lms + (1.0 - alpha) * prev_lms
            prev_box = box
            prev_lms = lms
            cur["bbox"] = [round(float(v), 2) for v in box]
            cur["landmarks"] = [[round(float(v), 2) for v in pt] for pt in lms]
        return out

    fwd = _ema_pass(filled, reverse=False)
    return _ema_pass(fwd, reverse=True)


def analyze_clip_faces(
    frames_rgb: list[np.ndarray],
    *,
    engine: LocalFaceEngine | None = None,
    ref_embedding: np.ndarray | None = None,
    sample_stride: int = 1,
    confidence_threshold: float = 0.72,
) -> dict[str, Any]:
    """Run YuNet + SFace tracking and Drama Studio framing/identity diagnostics on clip frames."""
    if not frames_rgb:
        raise ValueError("Cannot analyze faces on empty frame list")
    eng = engine or LocalFaceEngine(score_threshold=0.60)
    cv2 = eng.cv2
    n = len(frames_rgb)
    stride = max(1, int(sample_stride))

    raw_primary: list[dict[str, Any] | None] = [None] * n
    all_detections: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    embeddings: list[tuple[int, np.ndarray]] = []
    skin_ratios: list[float] = []
    face_lumas: list[float] = []
    face_crs: list[float] = []
    face_cbs: list[float] = []
    competing_multi_frames = 0
    detected_frames = 0

    prev_primary_box: list[float] | None = None
    sampled_indices = list(range(0, n, stride))
    if (n - 1) not in sampled_indices:
        sampled_indices.append(n - 1)

    for idx in sampled_indices:
        frame = frames_rgb[idx]
        h, w = frame.shape[:2]
        compute_emb = (idx == sampled_indices[0]) or (idx == sampled_indices[-1]) or (idx % max(1, len(sampled_indices) // 6) == 0)
        dets = eng.detect_rgb(frame, max_edge=960, compute_embedding=compute_emb)
        all_detections[idx] = [
            {k: v for k, v in d.items() if k != "embedding"} for d in dets
        ]
        if not dets:
            continue
        detected_frames += 1

        # Track consistent primary face via IoU + area score
        if prev_primary_box is not None and len(dets) > 1:
            chosen = max(dets, key=lambda d: _iou(prev_primary_box, d["bbox"]) * 0.65 + (d["area"] / max(dets[0]["area"], 1.0)) * 0.35)
        else:
            chosen = dets[0]
        prev_primary_box = chosen["bbox"]

        if len(dets) > 1:
            second = next((d for d in dets if d is not chosen), dets[1])
            if second["area"] >= 0.45 * chosen["area"]:
                competing_multi_frames += 1

        skin_prob = _skin_probability_mask(frame, cv2)
        mask, skin_ratio = _build_feathered_face_mask(h, w, chosen["bbox"], chosen["landmarks"], skin_prob, cv2)
        skin_ratios.append(skin_ratio)

        # Measure skin luminance & YCrCb skin tone inside active skin mask
        active = mask >= 0.25
        if int(active.sum()) >= 24:
            rgb_f = frame.astype(np.float32) / 255.0
            luma = 0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb).astype(np.float32)
            face_lumas.append(float(np.median(luma[active])))
            face_crs.append(float(np.median(ycrcb[..., 1][active])))
            face_cbs.append(float(np.median(ycrcb[..., 2][active])))

        if chosen.get("embedding") is not None:
            embeddings.append((idx, chosen["embedding"]))

        raw_primary[idx] = {k: v for k, v in chosen.items() if k != "embedding"}
        raw_primary[idx]["valid_skin_ratio"] = round(skin_ratio, 4)

    # Propagate sampled detections to intermediate frames if stride > 1
    if stride > 1:
        for i in range(n):
            if raw_primary[i] is None:
                left = max((j for j in sampled_indices if j < i), default=None)
                right = min((j for j in sampled_indices if j > i), default=None)
                if left is not None and right is not None and raw_primary[left] is not None and raw_primary[right] is not None:
                    t = (i - left) / float(right - left)
                    a = raw_primary[left]
                    b = raw_primary[right]
                    assert a is not None and b is not None
                    raw_primary[i] = {
                        **a,
                        "bbox": [round(a["bbox"][d] * (1.0 - t) + b["bbox"][d] * t, 2) for d in range(4)],
                        "landmarks": [
                            [round(a["landmarks"][p][d] * (1.0 - t) + b["landmarks"][p][d] * t, 2) for d in range(2)]
                            for p in range(len(a["landmarks"]))
                        ],
                        "interpolated": True,
                    }

    smoothed_track = _smooth_track_sequence(raw_primary, alpha=0.35)
    n_sampled = max(1, len(sampled_indices))
    face_detected_ratio = detected_frames / float(n_sampled)
    multi_face_ratio = competing_multi_frames / float(max(1, detected_frames))
    valid_dets = [raw_primary[i] for i in sampled_indices if raw_primary[i] is not None]
    mean_conf = float(np.mean([d["confidence"] for d in valid_dets])) if valid_dets else 0.0
    mean_skin_ratio = float(np.mean(skin_ratios)) if skin_ratios else 0.0
    occluded_frames = sum(1 for r in skin_ratios if r < 0.25)
    occlusion_ratio = occluded_frames / float(max(1, len(skin_ratios)))

    eyelines = [d["eyeline_y_ratio"] for d in valid_dets]
    headrooms = [d["headroom_ratio"] for d in valid_dets]
    scales = [d["measured_shot_scale"] for d in valid_dets]
    eyeline_med = round(float(np.median(eyelines)), 4) if eyelines else None
    headroom_min = round(float(min(headrooms)), 4) if headrooms else None
    eyeline_risk = bool(eyelines and any(not (0.25 <= e <= 0.38) for e in eyelines))
    headroom_risk = bool(headrooms and headroom_min is not None and headroom_min < 0.05)

    # Identity consistency (intra-shot & against optional reference face)
    intra_sims: list[float] = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            intra_sims.append(float(np.clip(np.dot(embeddings[i][1], embeddings[j][1]), -1.0, 1.0)))
    ref_sims: list[tuple[int, float]] = []
    if ref_embedding is not None:
        for f_idx, emb in embeddings:
            ref_sims.append((f_idx, float(np.clip(np.dot(emb, ref_embedding), -1.0, 1.0))))
    intra_min = round(min(intra_sims), 4) if intra_sims else None
    intra_mean = round(float(np.mean(intra_sims)), 4) if intra_sims else None
    ref_min = round(min(s for _, s in ref_sims), 4) if ref_sims else None
    drift_frames = [f_idx for f_idx, s in ref_sims if s < 0.36]
    identity_drift_risk = bool(
        (intra_min is not None and intra_min < 0.55)
        or (ref_min is not None and ref_min < 0.36)
    )

    # Dominant shot scale
    dominant_scale = max(set(scales), key=scales.count) if scales else None
    # Mean normalized embedding for cross-shot scene identity checks
    clip_embedding = None
    if embeddings:
        avg_emb = np.mean([e for _, e in embeddings], axis=0)
        norm = float(np.linalg.norm(avg_emb))
        if norm > 1e-10:
            clip_embedding = avg_emb / norm

    # Determine eligibility for local feathered face correction (NO blind fixing!)
    skip_reason: str | None = None
    if face_detected_ratio < 0.35 or not valid_dets:
        skip_reason = "no_reliable_face"
    elif mean_conf < confidence_threshold:
        skip_reason = "low_confidence"
    elif multi_face_ratio >= 0.25:
        skip_reason = "multi_face_ambiguous"
    elif occlusion_ratio > 0.35 or mean_skin_ratio < 0.22:
        skip_reason = "occluded_face"

    return {
        "face_detected_ratio": round(face_detected_ratio, 4),
        "detected_frames": detected_frames,
        "sampled_frames": len(sampled_indices),
        "multi_face_ratio": round(multi_face_ratio, 4),
        "mean_confidence": round(mean_conf, 4),
        "mean_skin_ratio": round(mean_skin_ratio, 4),
        "occlusion_ratio": round(occlusion_ratio, 4),
        "eyeline_y_median": eyeline_med,
        "eyeline_risk": eyeline_risk,
        "headroom_ratio_min": headroom_min,
        "headroom_risk": headroom_risk,
        "measured_shot_scale": dominant_scale,
        "intra_shot_sface_min": intra_min,
        "intra_shot_sface_mean": intra_mean,
        "ref_face_sface_min": ref_min,
        "identity_drift_risk": identity_drift_risk,
        "drift_frames": drift_frames,
        "face_luma_median": round(float(np.median(face_lumas)), 5) if face_lumas else None,
        "face_cr_median": round(float(np.median(face_crs)), 3) if face_crs else None,
        "face_cb_median": round(float(np.median(face_cbs)), 3) if face_cbs else None,
        "eligible_for_correction": skip_reason is None,
        "ineligible_reason": skip_reason,
        "track": smoothed_track,
        "all_detections": all_detections,
        "clip_embedding": clip_embedding,
    }


def apply_face_correction_to_frames(
    frames_rgb: list[np.ndarray],
    face_analysis: dict[str, Any],
    *,
    target_luma: float | None = None,
    target_cr: float | None = None,
    target_cb: float | None = None,
    v2_cfg: dict[str, Any] | None = None,
    engine: LocalFaceEngine | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Apply frequency-separated local feathered skin exposure & tone correction (NO repainting).

    Preserves 100% of high-frequency skin pores/wrinkles by adjusting only the low-frequency
    band inside a smoothly feathered skin mask with eye/mouth protection.
    """
    f_cfg = feature_dict(v2_cfg or {"faces": True}, "faces")
    if not f_cfg.get("enabled", True):
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "disabled_by_config",
            "no_face_repainting": True,
        }

    if not face_analysis.get("eligible_for_correction", False):
        return frames_rgb, {
            "applied": False,
            "skipped_reason": face_analysis.get("ineligible_reason") or "ineligible",
            "no_face_repainting": True,
        }

    cur_luma = face_analysis.get("face_luma_median")
    cur_cr = face_analysis.get("face_cr_median")
    cur_cb = face_analysis.get("face_cb_median")
    if cur_luma is None or cur_cr is None or cur_cb is None:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "no_skin_pixels",
            "no_face_repainting": True,
        }

    # Natural portrait exposure target (gentle pull toward scene face target or healthy [0.36..0.60] band)
    if target_luma is not None:
        goal_luma = _clamp(target_luma, 0.24, 0.72)
    elif cur_luma < 0.34:
        goal_luma = min(0.44, cur_luma + 0.55 * (0.44 - cur_luma))
    elif cur_luma > 0.68:
        goal_luma = max(0.58, cur_luma - 0.50 * (cur_luma - 0.58))
    else:
        goal_luma = cur_luma

    # Bounded exposure multiplier & subtle Cr/Cb flesh-axis nudge
    max_gain_up = _clamp(float(f_cfg.get("max_exposure_gain_up", 1.15)), 1.0, 1.22)
    max_gain_dn = _clamp(float(f_cfg.get("max_exposure_gain_down", 0.88)), 0.80, 1.0)
    raw_gain = goal_luma / max(cur_luma, 0.05)
    exp_gain = _clamp(1.0 + 0.70 * (raw_gain - 1.0), max_gain_dn, max_gain_up)

    goal_cr = _clamp(target_cr, 140.0, 162.0) if target_cr is not None else _clamp(cur_cr, 142.0, 158.0)
    goal_cb = _clamp(target_cb, 102.0, 120.0) if target_cb is not None else _clamp(cur_cb, 106.0, 118.0)
    d_cr = _clamp((goal_cr - cur_cr) * 0.45, -4.5, 4.5)
    d_cb = _clamp((goal_cb - cur_cb) * 0.45, -4.5, 4.5)

    # Deadband: do not touch faces that are already well-exposed & balanced
    if abs(exp_gain - 1.0) < 0.018 and abs(d_cr) < 0.8 and abs(d_cb) < 0.8:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "already_balanced",
            "exposure_gain": round(exp_gain, 4),
            "delta_cr": round(d_cr, 3),
            "delta_cb": round(d_cb, 3),
            "no_face_repainting": True,
        }

    cv2 = load_opencv()
    track = face_analysis["track"]
    out_frames: list[np.ndarray] = []
    after_lumas: list[float] = []
    hf_ratios: list[float] = []

    for idx, frame in enumerate(frames_rgb):
        tr = track[idx] if idx < len(track) else None
        if tr is None:
            out_frames.append(frame.copy())
            continue
        h, w = frame.shape[:2]
        skin_prob = _skin_probability_mask(frame, cv2)
        mask, valid_ratio = _build_feathered_face_mask(h, w, tr["bbox"], tr["landmarks"], skin_prob, cv2)
        if valid_ratio < 0.18 or float(mask.max()) < 0.1:
            out_frames.append(frame.copy())
            continue

        # Frequency separation: adjust ONLY low-frequency YCrCb tone, keep high-frequency skin texture untouched!
        bw = float(tr["bbox"][2])
        sep_k = max(7, int(round(bw * 0.08)) | 1)
        rgb_f = frame.astype(np.float32)
        low_rgb = cv2.GaussianBlur(rgb_f, (sep_k, sep_k), 0.0)
        high_rgb = rgb_f - low_rgb

        low_u8 = np.clip(np.rint(low_rgb), 0, 255).astype(np.uint8)
        ycrcb = cv2.cvtColor(low_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        # Smooth exposure curve on low-frequency luminance (protects specular highlights via shoulder taper)
        y_norm = ycrcb[..., 0] / 255.0
        shoulder = np.clip((0.95 - y_norm) / 0.25, 0.15, 1.0)
        eff_gain = 1.0 + (exp_gain - 1.0) * shoulder
        ycrcb[..., 0] = np.clip(ycrcb[..., 0] * eff_gain, 0.0, 255.0)
        ycrcb[..., 1] = np.clip(ycrcb[..., 1] + d_cr, 0.0, 255.0)
        ycrcb[..., 2] = np.clip(ycrcb[..., 2] + d_cb, 0.0, 255.0)

        low_adj_rgb = cv2.cvtColor(np.rint(ycrcb).astype(np.uint8), cv2.COLOR_YCrCb2RGB).astype(np.float32)
        # Re-inject exact untouched high-frequency skin texture!
        reconstructed = np.clip(low_adj_rgb + high_rgb, 0.0, 255.0)

        m3 = mask[..., None]
        blended = rgb_f * (1.0 - m3) + reconstructed * m3
        out_u8 = np.rint(np.clip(blended, 0.0, 255.0)).astype(np.uint8)
        out_frames.append(out_u8)

        # Sample post metrics on sparse frames
        if idx in (0, len(frames_rgb) // 2, len(frames_rgb) - 1):
            active = mask >= 0.25
            if int(active.sum()) >= 24:
                l_after = (0.2126 * out_u8[..., 0] + 0.7152 * out_u8[..., 1] + 0.0722 * out_u8[..., 2]) / 255.0
                after_lumas.append(float(np.median(l_after[active])))
                # Texture preservation ratio inside face mask
                hf_before = float(np.sqrt(np.mean(high_rgb[active] ** 2))) + 1e-6
                low_after = cv2.GaussianBlur(out_u8.astype(np.float32), (sep_k, sep_k), 0.0)
                hf_after = float(np.sqrt(np.mean((out_u8.astype(np.float32) - low_after)[active] ** 2))) + 1e-6
                hf_ratios.append(hf_after / hf_before)

    # Verify identity preservation (SFace cosine before vs after) on mid frame
    sface_before_after = None
    try:
        eng = engine or LocalFaceEngine(score_threshold=0.60)
        mid = len(frames_rgb) // 2
        d_bef = eng.detect_rgb(frames_rgb[mid], compute_embedding=True)
        d_aft = eng.detect_rgb(out_frames[mid], compute_embedding=True)
        if d_bef and d_aft and d_bef[0].get("embedding") is not None and d_aft[0].get("embedding") is not None:
            sface_before_after = round(float(np.clip(np.dot(d_bef[0]["embedding"], d_aft[0]["embedding"]), -1.0, 1.0)), 4)
    except Exception:
        sface_before_after = None

    return out_frames, {
        "applied": True,
        "skipped_reason": None,
        "no_face_repainting": True,
        "exposure_gain": round(exp_gain, 4),
        "delta_cr": round(d_cr, 3),
        "delta_cb": round(d_cb, 3),
        "face_luma_before": cur_luma,
        "face_luma_after": round(float(np.median(after_lumas)), 5) if after_lumas else cur_luma,
        "skin_hf_retention_ratio": round(float(np.median(hf_ratios)), 4) if hf_ratios else 1.0,
        "face_sface_before_after_cosine": sface_before_after,
    }


def summarize_face_analysis_public(face_analysis: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky per-frame track arrays & raw numpy vectors for clean JSON reporting."""
    return {
        k: v
        for k, v in face_analysis.items()
        if k not in ("track", "all_detections", "clip_embedding")
    }
