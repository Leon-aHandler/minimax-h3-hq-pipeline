"""P0.4 Per-clip review loop: simultaneous improvement + degradation gates, rollback, and visual evidence.

Evaluates every candidate processed clip against its original BT.709-conformed baseline:
  - Checks whether targeted goals actually improved
  - Enforces hard degradation guardrails (highlight clipping, black crush, texture/clay collapse,
    oversharpening, SSIM corruption, flicker increase, face identity SFace drop)
  - Automatically rolls back any rejected candidate to the original clip (never dropping clips)
  - Flags clips with severe intrinsic raw defects as ``needs_retake: true``
  - Renders side-by-side before/after review strips with telemetry badges into ``v2_evidence/``
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

from post_v2_color import aggregate_quality_stats
from post_v2_media import DEFAULT_V2_CONFIG, load_font


def compute_frame_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Fast windowed luma SSIM between two RGB24 uint8 arrays of identical shape."""
    if img_a.shape != img_b.shape:
        h = min(img_a.shape[0], img_b.shape[0])
        w = min(img_a.shape[1], img_b.shape[1])
        img_a = img_a[:h, :w]
        img_b = img_b[:h, :w]
    a = (0.2126 * img_a[..., 0] + 0.7152 * img_a[..., 1] + 0.0722 * img_a[..., 2]).astype(np.float64) / 255.0
    b = (0.2126 * img_b[..., 0] + 0.7152 * img_b[..., 1] + 0.0722 * img_b[..., 2]).astype(np.float64) / 255.0
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_a = uniform_filter(a, size=7)
    mu_b = uniform_filter(b, size=7)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = np.maximum(0.0, uniform_filter(a * a, size=7) - mu_a2)
    sig_b2 = np.maximum(0.0, uniform_filter(b * b, size=7) - mu_b2)
    sig_ab = uniform_filter(a * b, size=7) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return round(float(np.mean(num / np.maximum(den, 1e-12))), 5)


def measure_temporal_flicker(frames_rgb: list[np.ndarray]) -> dict[str, float]:
    if len(frames_rgb) < 2:
        return {"flicker_std": 0.0, "mean_frame_diff": 0.0, "freeze_ratio": 0.0}
    means = []
    diffs = []
    frozen = 0
    for i, f in enumerate(frames_rgb):
        luma = (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]).astype(np.float32) / 255.0
        means.append(float(np.mean(luma)))
        if i > 0:
            prev = frames_rgb[i - 1]
            d = float(np.mean(np.abs(f.astype(np.float32) - prev.astype(np.float32)))) / 255.0
            diffs.append(d)
            if d < 0.0012:
                frozen += 1
    m_arr = np.array(means, dtype=np.float64)
    if len(m_arr) >= 3:
        # Second-difference isolates high-frequency frame flicker while ignoring linear lighting ramps
        d2 = np.diff(m_arr, n=2)
        flicker_std = float(np.std(d2))
    else:
        flicker_std = float(np.std(np.diff(m_arr)))
    return {
        "flicker_std": round(flicker_std, 6),
        "mean_frame_diff": round(float(np.mean(diffs)), 5) if diffs else 0.0,
        "freeze_ratio": round(frozen / float(max(1, len(diffs))), 4),
    }


def _color_distance(stats: dict[str, Any], target: dict[str, Any] | None) -> float | None:
    if not target:
        return None
    dy = abs(float(stats["medY"]) - float(target["medY"])) / 0.15
    dp05 = abs(float(stats["p05"]) - float(target["p05"])) / 0.06
    drb = abs(math.log(max(float(stats["rb_ratio"]), 1e-3) / max(float(target["rb_ratio"]), 1e-3))) / 0.14
    dgb = abs(math.log(max(float(stats["gb_ratio"]), 1e-3) / max(float(target["gb_ratio"]), 1e-3))) / 0.12
    return round(dy + 0.6 * dp05 + drb + 0.7 * dgb, 5)


def evaluate_clip_candidate(
    clip_id: str,
    before_frames: list[np.ndarray],
    after_frames: list[np.ndarray],
    *,
    scene_target: dict[str, Any] | None = None,
    face_before: dict[str, Any] | None = None,
    face_apply_info: dict[str, Any] | None = None,
    temporal_info: dict[str, Any] | None = None,
    mask_info: dict[str, Any] | None = None,
    stages_applied: list[str] | None = None,
    review_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a processed candidate against original frames with dual improvement/degradation gates."""
    rcfg = {**DEFAULT_V2_CONFIG["review"], **(review_cfg or {})}
    stages = list(stages_applied or [])

    # Subsample up to 9 evenly spaced frames for fast consistent scoring
    n = min(len(before_frames), len(after_frames))
    if n == 0:
        return {
            "clip_id": clip_id,
            "decision": "rolled_back",
            "applied": False,
            "rolled_back": True,
            "rollback_reasons": ["empty_candidate_frames"],
            "needs_retake": True,
            "retake_reasons": ["empty_clip_frames"],
        }
    idxs = sorted({round(i * (n - 1) / max(1, min(9, n) - 1)) for i in range(min(9, n))})
    bef_sub = [before_frames[i] for i in idxs]
    aft_sub = [after_frames[i] for i in idxs]

    m_before = aggregate_quality_stats(bef_sub)
    m_after = aggregate_quality_stats(aft_sub)
    t_before = measure_temporal_flicker(before_frames)
    t_after = measure_temporal_flicker(after_frames)
    m_before.update(t_before)
    m_after.update(t_after)

    dist_before = _color_distance(m_before, scene_target)
    dist_after = _color_distance(m_after, scene_target)
    if dist_before is not None and dist_after is not None:
        m_before["scene_color_distance"] = dist_before
        m_after["scene_color_distance"] = dist_after

    ssims = [compute_frame_ssim(a, b) for a, b in zip(bef_sub, aft_sub)]
    mean_ssim = round(float(np.mean(ssims)), 5) if ssims else 1.0
    mean_mad = round(
        float(np.mean([np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) for a, b in zip(bef_sub, aft_sub)])),
        4,
    )

    # 1. Intrinsic source retake diagnostics (independent of V2 candidate acceptance)
    retake_reasons: list[str] = []
    if m_before["medY"] > 0.88 or m_before["highlight_clip_ratio"] > 0.35:
        retake_reasons.append(f"source_severely_overexposed (medY={m_before['medY']:.3f}, clip={m_before['highlight_clip_ratio']:.2%})")
    if m_before["medY"] < 0.055 and m_before["p95"] < 0.18:
        retake_reasons.append(f"source_severely_underexposed (medY={m_before['medY']:.3f})")
    if t_before["freeze_ratio"] > 0.75 and len(before_frames) >= 12:
        retake_reasons.append(f"source_mostly_frozen (freeze_ratio={t_before['freeze_ratio']:.2f})")
    if face_before and face_before.get("identity_drift_risk"):
        retake_reasons.append(
            f"source_face_identity_drift (intra_min={face_before.get('intra_shot_sface_min')}, ref_min={face_before.get('ref_face_sface_min')})"
        )

    if not stages:
        return {
            "clip_id": clip_id,
            "decision": "skipped",
            "applied": False,
            "rolled_back": False,
            "stages_applied": [],
            "improvements": [],
            "degradation_reasons": [],
            "rollback_reasons": [],
            "needs_retake": bool(retake_reasons),
            "retake_reasons": retake_reasons,
            "metrics_before": m_before,
            "metrics_after": m_after,
            "frame_ssim_mean": 1.0,
            "pixel_mad": 0.0,
            "sample_indices": idxs,
        }

    # 2. Degradation guardrails (hard fail -> rollback)
    degradations: list[str] = []
    hi_inc = m_after["highlight_clip_ratio"] - m_before["highlight_clip_ratio"]
    if hi_inc > float(rcfg["max_highlight_clip_increase"]):
        degradations.append(f"highlight_clip_increased ({hi_inc:+.4f})")

    blk_inc = m_after["black_crush_ratio"] - m_before["black_crush_ratio"]
    if blk_inc > float(rcfg["max_black_crush_increase"]):
        degradations.append(f"black_crush_increased ({blk_inc:+.4f})")

    hf_ratio = m_after["hf_energy"] / max(m_before["hf_energy"], 1e-5)
    if m_before["hf_energy"] > 0.008:
        if hf_ratio < float(rcfg["min_hf_energy_ratio"]):
            degradations.append(f"texture_blur_collapse (hf_ratio={hf_ratio:.3f})")
        elif hf_ratio > float(rcfg["max_hf_energy_ratio"]):
            degradations.append(f"oversharpen_artifact (hf_ratio={hf_ratio:.3f})")

    # Face identity preservation gate
    face_cos = (face_apply_info or {}).get("face_sface_before_after_cosine")
    if face_cos is not None and float(face_cos) < float(rcfg["min_face_sface_cosine"]):
        degradations.append(f"face_identity_degraded (sface_cosine={face_cos:.4f})")
    skin_hf = (face_apply_info or {}).get("skin_hf_retention_ratio")
    if skin_hf is not None and float(skin_hf) < 0.82:
        degradations.append(f"face_skin_texture_lost (hf_retention={skin_hf:.3f})")

    # Structural fidelity gate (relaxed slightly when stabilization crop or explicit mask overlay moved pixels)
    has_geom_or_mask = any(s in stages for s in ("stabilize", "masks"))
    ssim_floor = float(rcfg["min_frame_ssim"]) - (0.14 if has_geom_or_mask else 0.0)
    if mean_ssim < ssim_floor:
        degradations.append(f"structural_ssim_too_low (ssim={mean_ssim:.4f} < {ssim_floor:.2f})")

    # Flicker increase gate
    if t_after["flicker_std"] > 0.006 and t_after["flicker_std"] > max(t_before["flicker_std"], 1e-5) * float(rcfg["max_flicker_increase_ratio"]):
        degradations.append(
            f"temporal_flicker_worsened ({t_before['flicker_std']:.5f} -> {t_after['flicker_std']:.5f})"
        )

    # Mask failure gate
    if mask_info and mask_info.get("failed"):
        degradations.append(f"mask_stage_failed ({mask_info.get('error')})")

    # 3. Positive improvement criteria
    improvements: list[str] = []
    if dist_before is not None and dist_after is not None and dist_after < dist_before - 0.02:
        improvements.append(f"scene_color_distance_reduced ({dist_before:.3f} -> {dist_after:.3f})")
    if m_before["p05"] > 0.09 and m_after["p05"] < m_before["p05"] - 0.006:
        improvements.append(f"milky_black_grounded ({m_before['p05']:.4f} -> {m_after['p05']:.4f})")
    if "faces" in stages and face_apply_info and face_apply_info.get("applied"):
        b_fl = face_apply_info.get("face_luma_before")
        a_fl = face_apply_info.get("face_luma_after")
        if b_fl is not None and a_fl is not None and abs(a_fl - b_fl) > 0.004:
            improvements.append(f"face_exposure_refined ({b_fl:.3f} -> {a_fl:.3f})")
    if temporal_info and temporal_info.get("applied"):
        if t_after["flicker_std"] < t_before["flicker_std"] * 0.96:
            improvements.append(f"flicker_reduced ({t_before['flicker_std']:.5f} -> {t_after['flicker_std']:.5f})")
        if temporal_info.get("jitter_after_px", 999) < temporal_info.get("jitter_before_px", 0) * 0.90:
            improvements.append(
                f"jitter_stabilized ({temporal_info['jitter_before_px']:.2f}px -> {temporal_info['jitter_after_px']:.2f}px)"
            )
        if m_after["noise_sigma"] < m_before["noise_sigma"] * 0.94:
            improvements.append(f"noise_reduced ({m_before['noise_sigma']:.5f} -> {m_after['noise_sigma']:.5f})")
    if "masks" in stages and mask_info and mask_info.get("applied") and not mask_info.get("failed"):
        improvements.append("mask_composite_applied")
    if mean_mad >= 0.35 and not improvements and "color_match" in stages and dist_before is None:
        improvements.append(f"bounded_color_applied (mad={mean_mad:.2f})")

    # Dual gate decision: MUST satisfy zero degradations AND at least one genuine improvement
    if degradations:
        decision = "rolled_back"
        rolled_back = True
        applied = False
        rollback_reasons = list(degradations)
    elif not improvements:
        decision = "rolled_back"
        rolled_back = True
        applied = False
        rollback_reasons = ["no_measurable_improvement"]
    else:
        decision = "accepted"
        rolled_back = False
        applied = True
        rollback_reasons = []

    return {
        "clip_id": clip_id,
        "decision": decision,
        "applied": applied,
        "rolled_back": rolled_back,
        "stages_applied": stages,
        "improvements": improvements,
        "degradation_reasons": degradations,
        "rollback_reasons": rollback_reasons,
        "needs_retake": bool(retake_reasons),
        "retake_reasons": retake_reasons,
        "metrics_before": m_before,
        "metrics_after": m_after,
        "hf_energy_ratio": round(hf_ratio, 4),
        "frame_ssim_mean": mean_ssim,
        "pixel_mad": mean_mad,
        "sample_indices": idxs,
    }


def render_clip_review_image(
    out_path: Path,
    clip_id: str,
    before_frame: np.ndarray,
    after_frame: np.ndarray,
    review_result: dict[str, Any],
) -> Path:
    """Render side-by-side before/after review evidence PNG with status badge and metrics."""
    im_b = Image.fromarray(before_frame, mode="RGB")
    im_a = Image.fromarray(after_frame, mode="RGB")
    tw = min(560, max(240, im_b.width))
    th = max(140, round(tw * im_b.height / max(1, im_b.width)))
    tb = im_b.resize((tw, th), Image.Resampling.LANCZOS)
    ta = im_a.resize((tw, th), Image.Resampling.LANCZOS)

    pad = 16
    hdr = 64
    ftr = 74
    cw = tw * 2 + pad * 3
    ch = hdr + th + ftr + pad
    canvas = Image.new("RGB", (cw, ch), "#11141c")
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(18)
    f_small = load_font(13)

    decision = str(review_result.get("decision", "skipped")).upper()
    badge_col = {"ACCEPTED": "#34d399", "ROLLED_BACK": "#f87171", "SKIPPED": "#fbbf24"}.get(decision, "#94a3b8")
    stages_str = ", ".join(review_result.get("stages_applied") or ["none"])
    draw.text((pad, 10), f"V2 Clip Review  |  {clip_id}  [{decision}]", fill=badge_col, font=f_title)
    draw.text((pad, 36), f"Stages: {stages_str}  |  SSIM: {review_result.get('frame_ssim_mean', 1.0):.4f}  |  MAD: {review_result.get('pixel_mad', 0.0):.2f}", fill="#cbd5e1", font=f_small)

    canvas.paste(tb, (pad, hdr))
    canvas.paste(ta, (pad * 2 + tw, hdr))
    draw.rectangle([pad, hdr, pad + tw - 1, hdr + th - 1], outline="#d99a4e", width=2)
    draw.rectangle([pad * 2 + tw, hdr, pad * 2 + tw * 2 - 1, hdr + th - 1], outline=badge_col, width=2)

    mb = review_result.get("metrics_before") or {}
    ma = review_result.get("metrics_after") or {}
    fy = hdr + th + 8
    draw.text(
        (pad, fy),
        f"BEFORE  p05={mb.get('p05', 0):.3f}  medY={mb.get('medY', 0):.3f}  R/B={mb.get('rb_ratio', 1):.2f}  HF={mb.get('hf_energy', 0):.4f}",
        fill="#e2b980",
        font=f_small,
    )
    draw.text(
        (pad * 2 + tw, fy),
        f"CANDIDATE  p05={ma.get('p05', 0):.3f}  medY={ma.get('medY', 0):.3f}  R/B={ma.get('rb_ratio', 1):.2f}  HF={ma.get('hf_energy', 0):.4f}",
        fill=badge_col,
        font=f_small,
    )
    note_list = review_result.get("rollback_reasons") or review_result.get("improvements") or ["unchanged"]
    note_txt = " | ".join(str(x) for x in note_list[:3])
    draw.text((pad, fy + 26), f"Verdict Note: {note_txt[:130]}", fill="#94a3b8", font=f_small)
    if review_result.get("needs_retake"):
        draw.text((pad, fy + 46), f"RETAKE FLAG: {'; '.join(review_result.get('retake_reasons') or [])[:120]}", fill="#f87171", font=f_small)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
