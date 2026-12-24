"""P0.1 Cross-model quality & color matching (H3 / Google Flow / mixed scenes).

Reuses post_color's per-scene hero/median ASC CDL solver and canonical BT.709 conversion
(strictly single conversion, never double-converting color space or equalizing across
different scene_ids). Adds edge sharpness and high-frequency noise estimation with bounded
texture/sharpness compensation that preserves artistic light color and natural film texture.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

import post_color
from post_v2_media import (
    bt709_to_linear,
    feature_dict,
    linear_to_bt709,
    sample_clip_rgb_frames,
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def measure_frame_quality(rgb_u8: np.ndarray) -> dict[str, float]:
    """Compute luma percentiles, WB, edge sharpness (Tenengrad/Laplacian), and MAD noise sigma."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]

    p05, p10, med_y, p90, p95 = [float(v) for v in np.percentile(luma, [5, 10, 50, 90, 95])]
    highlight_clip = float(np.mean(luma >= 0.96))
    black_crush = float(np.mean(luma <= 0.025))

    mid_mask = (luma >= 0.06) & (luma <= 0.92)
    flat_rgb = rgb.reshape(-1, 3)
    wb_px = flat_rgb[mid_mask.reshape(-1)] if int(mid_mask.sum()) >= 64 else flat_rgb
    r50, g50, b50 = [float(v) for v in np.median(wb_px, axis=0)]
    rb_ratio = float(r50 / max(b50, 1e-3))
    gb_ratio = float(g50 / max(b50, 1e-3))
    chroma_med = float(np.median(np.max(wb_px, axis=1) - np.min(wb_px, axis=1)))

    # Edge sharpness: Sobel gradient RMS + 4-neighbor Laplacian RMS
    if luma.shape[0] > 6 and luma.shape[1] > 6:
        gx = sobel(luma, axis=1)
        gy = sobel(luma, axis=0)
        grad_mag = np.hypot(gx, gy)
        edge_sharpness = float(np.percentile(grad_mag, 90))
        lap = (
            -4.0 * luma[1:-1, 1:-1]
            + luma[:-2, 1:-1]
            + luma[2:, 1:-1]
            + luma[1:-1, :-2]
            + luma[1:-1, 2:]
        )
        hf_energy = float(np.sqrt(np.mean(lap * lap)))

        # Immerkaer (1996) 3x3 high-pass noise estimator on the smoothest 60% of pixels
        # Kernel: [[1,-2,1],[-2,4,-2],[1,-2,1]]
        imk = (
            luma[:-2, :-2] - 2.0 * luma[:-2, 1:-1] + luma[:-2, 2:]
            - 2.0 * luma[1:-1, :-2] + 4.0 * luma[1:-1, 1:-1] - 2.0 * luma[1:-1, 2:]
            + luma[2:, :-2] - 2.0 * luma[2:, 1:-1] + luma[2:, 2:]
        )
        g_inner = grad_mag[1:-1, 1:-1]
        smooth_thr = float(np.percentile(g_inner, 60))
        smooth_res = np.abs(imk[g_inner <= smooth_thr]) if np.any(g_inner <= smooth_thr) else np.abs(imk).ravel()
        # Median absolute deviation scaled to Gaussian noise std in [0, 1] luma units
        noise_sigma = float(np.median(smooth_res) * math.sqrt(math.pi / 2.0) / (6.0 * 0.6745))
    else:
        edge_sharpness = 0.0
        hf_energy = 0.0
        noise_sigma = 0.0

    return {
        "p05": round(p05, 5),
        "p10": round(p10, 5),
        "medY": round(med_y, 5),
        "p90": round(p90, 5),
        "p95": round(p95, 5),
        "highlight_clip_ratio": round(highlight_clip, 5),
        "black_crush_ratio": round(black_crush, 5),
        "rb_ratio": round(rb_ratio, 5),
        "gb_ratio": round(gb_ratio, 5),
        "chroma_med": round(chroma_med, 5),
        "rgb_p50": [round(r50, 5), round(g50, 5), round(b50, 5)],
        "edge_sharpness": round(edge_sharpness, 5),
        "hf_energy": round(hf_energy, 5),
        "noise_sigma": round(noise_sigma, 5),
    }


def aggregate_quality_stats(samples_rgb: list[np.ndarray]) -> dict[str, Any]:
    if not samples_rgb:
        raise ValueError("Cannot aggregate color/quality stats from zero frames")
    per_frame = [measure_frame_quality(f) for f in samples_rgb]
    scalar_keys = (
        "p05", "p10", "medY", "p90", "p95",
        "highlight_clip_ratio", "black_crush_ratio",
        "rb_ratio", "gb_ratio", "chroma_med",
        "edge_sharpness", "hf_energy", "noise_sigma",
    )
    out: dict[str, Any] = {
        k: round(float(np.median([m[k] for m in per_frame])), 5) for k in scalar_keys
    }
    rgb_med = np.median([m["rgb_p50"] for m in per_frame], axis=0)
    out["rgb_p50"] = [round(float(v), 5) for v in rgb_med]
    # Frame-to-frame luma flicker across sampled frames
    meds = [m["medY"] for m in per_frame]
    out["sample_luma_std"] = round(float(np.std(meds)), 5) if len(meds) > 1 else 0.0
    return out


def _blend_cdl_with_identity(cdl: dict[str, Any], strength: float) -> dict[str, Any]:
    """Damp CDL toward identity to preserve artistic lighting & mood."""
    w = _clamp(strength, 0.0, 1.0)
    return {
        "slope": [round(1.0 + w * (float(v) - 1.0), 6) for v in cdl["slope"]],
        "offset": [round(w * float(v), 6) for v in cdl["offset"]],
        "power": [round(1.0 + w * (float(v) - 1.0), 6) for v in cdl["power"]],
        "saturation": round(1.0 + w * (float(cdl.get("saturation", 1.0)) - 1.0), 6),
    }


def _apply_texture_match_rgb(
    rgb_f32: np.ndarray,
    *,
    sharpness_delta: float = 0.0,
    denoise_strength: float = 0.0,
) -> np.ndarray:
    """Apply bounded contrast-adaptive sharpness or edge-preserving noise smoothing in float32 [0,1]."""
    out = rgb_f32
    if denoise_strength > 1e-4:
        # Mild edge-preserving luma smoothing: smooth small residuals only so edges & skin pores survive.
        sigma = 0.8 + 0.8 * denoise_strength
        blur = np.stack([gaussian_filter(out[..., c], sigma=sigma) for c in range(3)], axis=-1)
        diff = np.abs(out - blur)
        edge_gate = np.exp(-((diff / 0.055) ** 2))
        weight = _clamp(denoise_strength, 0.0, 0.35) * edge_gate
        out = out * (1.0 - weight) + blur * weight

    if sharpness_delta > 1e-4:
        # Bounded local contrast-adaptive sharpen (prevents haloing on high-contrast edges)
        blur = np.stack([gaussian_filter(out[..., c], sigma=1.0) for c in range(3)], axis=-1)
        detail = out - blur
        # Suppress extreme halos via soft clamp on detail magnitude
        detail = np.tanh(detail / 0.08) * 0.08
        amt = _clamp(sharpness_delta, 0.0, 0.35) * 1.15
        out = np.clip(out + amt * detail, 0.0, 1.0)
    elif sharpness_delta < -1e-4:
        # Mild de-oversharpen for overly crisp Veo/AI edges without turning skin into clay
        blur = np.stack([gaussian_filter(out[..., c], sigma=0.75) for c in range(3)], axis=-1)
        diff = np.abs(out - blur)
        # Only tame excessive micro-ringing edges, preserve smooth tonal areas & fine skin grain
        ring_gate = np.clip((diff - 0.015) / 0.06, 0.0, 1.0)
        amt = _clamp(-sharpness_delta, 0.0, 0.32) * 0.65 * ring_gate
        out = np.clip(out * (1.0 - amt) + blur * amt, 0.0, 1.0)

    return np.clip(out, 0.0, 1.0)


def apply_color_and_texture_to_frame(
    rgb_u8: np.ndarray,
    clip_plan: dict[str, Any],
) -> np.ndarray:
    """Apply bounded ASC CDL + bounded texture/sharpness/noise matching to one BT.709 RGB24 frame."""
    if not clip_plan.get("applied", False):
        return rgb_u8
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    cdl = clip_plan["cdl"]
    out_f = post_color._apply_cdl_array(rgb_f, cdl).astype(np.float32)
    out_f = _apply_texture_match_rgb(
        out_f,
        sharpness_delta=float(clip_plan.get("sharpness_delta", 0.0)),
        denoise_strength=float(clip_plan.get("denoise_strength", 0.0)),
    )
    return np.rint(out_f * 255.0).clip(0, 255).astype(np.uint8)


def build_ffmpeg_texture_filter(clip_plan: dict[str, Any]) -> str:
    """Build optional bounded FFmpeg texture/sharpness filter fragment (never over-sharpening)."""
    parts: list[str] = []
    denoise = float(clip_plan.get("denoise_strength", 0.0))
    sharp = float(clip_plan.get("sharpness_delta", 0.0))
    if denoise > 0.03:
        # Mild edge-preserving bilateral luma smooth
        sigma_s = round(0.8 + 1.2 * min(0.35, denoise), 3)
        sigma_r = round(0.025 + 0.03 * min(0.35, denoise), 4)
        parts.append(f"bilateral=sigmaS={sigma_s}:sigmaR={sigma_r}:planes=1")
    if sharp > 0.03:
        amt = round(_clamp(sharp, 0.0, 0.35), 4)
        parts.append(f"cas=strength={amt}")
    elif sharp < -0.03:
        sigma_s = round(0.7 + 1.0 * min(0.32, -sharp), 3)
        sigma_r = round(0.028 + 0.035 * min(0.32, -sharp), 4)
        parts.append(f"bilateral=sigmaS={sigma_s}:sigmaR={sigma_r}:planes=1")
    return ",".join(parts)


def analyze_cross_model_match(
    clips: list[dict[str, Any]],
    v2_cfg: dict[str, Any],
    *,
    sample_count: int = 7,
) -> dict[str, Any]:
    """Analyze per-scene cross-model color, black/highlight, sharpness, and noise matching.

    Strictly operates per ``scene_id`` (never equalizes across scenes) and never performs
    double color-space conversion.
    """
    m_cfg = feature_dict(v2_cfg, "match")
    if not m_cfg.get("enabled", True):
        return {
            "enabled": False,
            "skipped_reason": "disabled_by_config",
            "scenes": {},
            "clips": [
                {
                    "index": idx,
                    "id": str(c.get("id") or f"S{idx + 1:02d}"),
                    "scene_id": str(c.get("scene_id") or "SC01"),
                    "applied": False,
                    "skipped_reason": "disabled_by_config",
                    "cdl": {"slope": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "saturation": 1.0},
                    "sharpness_delta": 0.0,
                    "denoise_strength": 0.0,
                    "ffmpeg_filter": "",
                    "texture_filter": "",
                }
                for idx, c in enumerate(clips)
            ],
        }

    hero_policy = str(m_cfg.get("hero_policy", "median"))
    target_black_p05 = float(m_cfg.get("target_black_p05", 0.045))
    preserve_artistic = _clamp(float(m_cfg.get("strength", 0.85)), 0.15, 1.0)
    match_texture = bool(m_cfg.get("match_texture", True))
    max_sharpness_delta = _clamp(float(m_cfg.get("max_sharpness_delta", 0.30)), 0.0, 0.35)
    max_denoise_strength = _clamp(float(m_cfg.get("max_denoise_strength", 0.28)), 0.0, 0.35)

    entries: list[dict[str, Any]] = []
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, c in enumerate(clips):
        cid = str(c.get("id") or f"S{idx + 1:02d}")
        scene_id = str(c.get("scene_id") or "SC01")
        src_path = Path(c.get("video_override", {}).get("src") if isinstance(c.get("video_override"), dict) else c["src"]).resolve()
        in_s = float(c.get("in", c.get("in_s", 0.0)) or 0.0)
        out_raw = c.get("out", c.get("out_s"))
        out_s = float(out_raw) if out_raw is not None else None
        engine = str((c.get("origin") or {}).get("engine") or c.get("engine") or "unknown")

        samples, sample_ts, info = sample_clip_rgb_frames(
            src_path, in_s=in_s, out_s=out_s, sample_count=sample_count, max_edge=480
        )
        stats_before = aggregate_quality_stats(samples)
        entry = {
            "index": idx,
            "id": cid,
            "scene_id": scene_id,
            "engine": engine,
            "path": str(src_path),
            "in_s": in_s,
            "out_s": out_s if out_s is not None else info["video"]["duration_s"],
            "is_hero": bool(c.get("is_hero", False)),
            "source_color": {
                "space": info["video"]["color_space"],
                "primaries": info["video"]["color_primaries"],
                "transfer": info["video"]["color_transfer"],
                "range": info["video"]["color_range"],
                "already_bt709_tv": info["video"]["is_bt709_tv"],
            },
            "samples": samples,
            "sample_times_s": sample_ts,
            "stats_before": stats_before,
        }
        entries.append(entry)
        by_scene[scene_id].append(entry)

    scenes_summary: dict[str, Any] = {}
    clip_results: list[dict[str, Any]] = [None] * len(entries)  # type: ignore[list-item]

    for scene_id, members in by_scene.items():
        explicit_heroes = [m for m in members if m["is_hero"]]
        if explicit_heroes:
            hero = explicit_heroes[0]
            hero_is_explicit = True
        elif hero_policy == "first":
            hero = members[0]
            hero_is_explicit = False
        else:
            med_y_s = float(np.median([m["stats_before"]["medY"] for m in members]))
            med_rb_s = float(np.median([m["stats_before"]["rb_ratio"] for m in members]))
            med_gb_s = float(np.median([m["stats_before"]["gb_ratio"] for m in members]))

            def _dist(m: dict[str, Any]) -> float:
                st = m["stats_before"]
                return (
                    abs(st["medY"] - med_y_s) / 0.15
                    + abs(math.log(max(st["rb_ratio"], 1e-3) / max(med_rb_s, 1e-3))) / 0.12
                    + abs(math.log(max(st["gb_ratio"], 1e-3) / max(med_gb_s, 1e-3))) / 0.10
                )

            hero = min(members, key=_dist)
            hero_is_explicit = False

        if hero_is_explicit or hero_policy == "first" or len(members) == 1:
            ref_st = hero["stats_before"]
            ref_med_y = float(ref_st["medY"])
            ref_p05_raw = float(ref_st["p05"])
            ref_rgb_p50 = list(ref_st["rgb_p50"])
            ref_rb = float(ref_st["rb_ratio"])
            ref_gb = float(ref_st["gb_ratio"])
            ref_chroma = float(ref_st["chroma_med"])
            ref_sharp = float(ref_st["edge_sharpness"])
            ref_noise = float(ref_st["noise_sigma"])
        else:
            ref_med_y = float(np.median([m["stats_before"]["medY"] for m in members]))
            ref_p05_raw = float(np.median([m["stats_before"]["p05"] for m in members]))
            norm_chromas = []
            for m in members:
                rr, gg, bb = m["stats_before"]["rgb_p50"]
                yy = max(0.02, 0.2126 * rr + 0.7152 * gg + 0.0722 * bb)
                norm_chromas.append([rr / yy, gg / yy, bb / yy])
            med_chroma = np.median(norm_chromas, axis=0)
            c_luma = max(1e-4, float(0.2126 * med_chroma[0] + 0.7152 * med_chroma[1] + 0.0722 * med_chroma[2]))
            med_chroma = med_chroma / c_luma
            ref_rgb_p50 = [float(v * ref_med_y) for v in med_chroma]
            ref_rb = float(ref_rgb_p50[0] / max(ref_rgb_p50[2], 1e-3))
            ref_gb = float(ref_rgb_p50[1] / max(ref_rgb_p50[2], 1e-3))
            ref_chroma = float(np.median([m["stats_before"]["chroma_med"] for m in members]))
            ref_sharp = float(np.median([m["stats_before"]["edge_sharpness"] for m in members]))
            ref_noise = float(np.median([m["stats_before"]["noise_sigma"] for m in members]))

        if ref_p05_raw > 0.09:
            target_p05 = max(target_black_p05, min(0.085, target_black_p05 + 0.25 * (ref_p05_raw - target_black_p05)))
        else:
            target_p05 = max(0.020, min(ref_p05_raw, 0.085))

        scene_target = {
            "p05": round(target_p05, 5),
            "medY": round(ref_med_y, 5),
            "rgb_p50": [round(v, 5) for v in ref_rgb_p50],
            "rb_ratio": round(ref_rb, 5),
            "gb_ratio": round(ref_gb, 5),
            "chroma_med": round(ref_chroma, 5),
            "edge_sharpness": round(ref_sharp, 5),
            "noise_sigma": round(ref_noise, 5),
        }

        engines_in_scene = sorted({m["engine"] for m in members})
        before_y, after_y, before_rb, after_rb, before_sh, after_sh = [], [], [], [], [], []

        for m in members:
            is_hero_flag = m["id"] == hero["id"]
            raw_cdl = post_color._solve_clip_cdl(
                m["stats_before"],
                scene_target,
                is_explicit_hero=(is_hero_flag and (hero_is_explicit or hero_policy == "first")),
                target_black_p05=target_black_p05,
            )
            cdl = _blend_cdl_with_identity(raw_cdl, preserve_artistic)

            # Bounded sharpness & noise compensation across models inside the same scene
            sharp_delta = 0.0
            denoise_str = 0.0
            if match_texture and len(members) > 1 and not (is_hero_flag and hero_is_explicit):
                clip_sh = float(m["stats_before"]["edge_sharpness"])
                if clip_sh > 1e-4 and ref_sharp > 1e-4:
                    sh_ratio = ref_sharp / clip_sh
                    if sh_ratio > 1.16:
                        sharp_delta = round(_clamp((sh_ratio - 1.12) * 0.45, 0.0, max_sharpness_delta), 4)
                    elif sh_ratio < 0.86:
                        sharp_delta = round(-_clamp((0.88 - sh_ratio) * 0.55, 0.0, max_sharpness_delta), 4)
                clip_noise = float(m["stats_before"]["noise_sigma"])
                if clip_noise > max(0.008, ref_noise * 1.35):
                    excess = (clip_noise - ref_noise) / max(clip_noise, 1e-4)
                    denoise_str = round(_clamp(excess * 0.45, 0.0, max_denoise_strength), 4)

            is_cdl_nontrivial = (
                any(abs(v - 1.0) > 0.004 for v in cdl["slope"])
                or any(abs(v) > 0.002 for v in cdl["offset"])
                or any(abs(v - 1.0) > 0.004 for v in cdl["power"])
                or abs(float(cdl["saturation"]) - 1.0) > 0.005
            )
            is_tex_nontrivial = abs(sharp_delta) > 0.02 or denoise_str > 0.02
            applied = bool(is_cdl_nontrivial or is_tex_nontrivial)
            skipped_reason = None if applied else ("hero_reference_clip" if is_hero_flag else "within_scene_tolerance")

            plan_stub = {
                "applied": applied,
                "cdl": cdl,
                "sharpness_delta": sharp_delta,
                "denoise_strength": denoise_str,
            }
            if applied:
                transformed = [apply_color_and_texture_to_frame(f, plan_stub) for f in m["samples"]]
                stats_after = aggregate_quality_stats(transformed)
            else:
                stats_after = dict(m["stats_before"])

            before_y.append(m["stats_before"]["medY"])
            after_y.append(stats_after["medY"])
            before_rb.append(m["stats_before"]["rb_ratio"])
            after_rb.append(stats_after["rb_ratio"])
            before_sh.append(m["stats_before"]["edge_sharpness"])
            after_sh.append(stats_after["edge_sharpness"])

            cdl_ff = post_color.build_cdl_filter(cdl, keep_rgb12=False) if is_cdl_nontrivial else ""
            tex_ff = build_ffmpeg_texture_filter(plan_stub) if is_tex_nontrivial else ""
            clip_results[m["index"]] = {
                "index": m["index"],
                "id": m["id"],
                "scene_id": scene_id,
                "engine": m["engine"],
                "path": m["path"],
                "in_s": m["in_s"],
                "out_s": m["out_s"],
                "is_hero": is_hero_flag,
                "applied": applied,
                "skipped_reason": skipped_reason,
                "source_color": m["source_color"],
                "single_color_conversion": True,
                "stats_before": m["stats_before"],
                "stats_after": stats_after,
                "cdl": cdl,
                "sharpness_delta": sharp_delta,
                "denoise_strength": denoise_str,
                "ffmpeg_filter": cdl_ff,
                "texture_filter": tex_ff,
            }

        def _span(vals: list[float]) -> float:
            return round(max(vals) - min(vals), 5) if len(vals) > 1 else 0.0

        scenes_summary[scene_id] = {
            "hero_id": hero["id"],
            "clip_ids": [m["id"] for m in members],
            "engines": engines_in_scene,
            "cross_model_scene": len(engines_in_scene) > 1,
            "target": scene_target,
            "variance_before": {
                "medY_span": _span(before_y),
                "rb_span": _span(before_rb),
                "sharpness_span": _span(before_sh),
            },
            "variance_after": {
                "medY_span": _span(after_y),
                "rb_span": _span(after_rb),
                "sharpness_span": _span(after_sh),
            },
        }

    return {
        "schema_version": "post_v2_color.v1",
        "enabled": True,
        "hero_policy": hero_policy,
        "target_black_p05": target_black_p05,
        "preserve_artistic_strength": preserve_artistic,
        "cross_scene_equalization_forbidden": True,
        "scenes": scenes_summary,
        "clips": clip_results,
        "by_id": {c["id"]: c for c in clip_results},
    }
