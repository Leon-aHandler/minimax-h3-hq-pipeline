"""P1.2 Per-clip temporal processing: motion estimation, bounded deflicker, temporal denoise, and stabilization.

Strictly isolated per clip (zero cross-cut contamination). Uses OpenCV CPU feature tracking
(Lucas-Kanade + partial affine) and Farneback optical flow to:
  1. Classify intentional camera motion (static / pan / tilt / push_pull / handheld_shake / complex)
  2. Apply bounded deflicker (clamped gain <= +/-4%, preserving intentional lighting ramps)
  3. Apply motion-compensated temporal denoise (anti-ghosting pixel-delta gate)
  4. Apply bounded high-frequency jitter stabilization that preserves intentional pan/tilt/zoom
     and uses exact zoom/crop margin <= max_crop_ratio so ZERO black borders ever appear.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from post_v2_media import feature_dict, load_opencv


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def estimate_clip_motion(frames_rgb: list[np.ndarray], *, max_edge: int = 480) -> dict[str, Any]:
    """Estimate per-frame 2D camera affine motion (dx, dy, da, ds), jitter, and motion class."""
    n = len(frames_rgb)
    if n < 2:
        return {
            "motion_class": "static",
            "dx": [0.0],
            "dy": [0.0],
            "da": [0.0],
            "ds": [1.0],
            "inliers": [0],
            "mean_inliers": 0.0,
            "jitter_px": 0.0,
            "net_pan_px": 0.0,
            "net_tilt_px": 0.0,
            "net_zoom_ratio": 1.0,
            "mean_step_px": 0.0,
        }

    cv2 = load_opencv()
    h0, w0 = frames_rgb[0].shape[:2]
    scale = min(1.0, float(max_edge) / float(max(h0, w0)))
    sw = max(32, int(round(w0 * scale)))
    sh = max(32, int(round(h0 * scale)))
    inv_scale = 1.0 / max(scale, 1e-6)

    grays = [
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
        for f in frames_rgb
    ]

    dxs = [0.0]
    dys = [0.0]
    das = [0.0]
    dss = [1.0]
    inlier_counts = [0]

    for i in range(1, n):
        prev_g = grays[i - 1]
        curr_g = grays[i]
        pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=160, qualityLevel=0.015, minDistance=12, blockSize=5)
        if pts is None or len(pts) < 8:
            dxs.append(0.0)
            dys.append(0.0)
            das.append(0.0)
            dss.append(1.0)
            inlier_counts.append(0)
            continue
        nxt, status, _err = cv2.calcOpticalFlowPyrLK(
            prev_g, curr_g, pts, None, winSize=(17, 17), maxLevel=3
        )
        ok = (status.reshape(-1) == 1) if status is not None else np.zeros(len(pts), dtype=bool)
        p0 = pts[ok]
        p1 = nxt[ok]
        if len(p0) < 6:
            dxs.append(0.0)
            dys.append(0.0)
            das.append(0.0)
            dss.append(1.0)
            inlier_counts.append(len(p0))
            continue
        mat, inliers = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=500, confidence=0.98
        )
        if mat is None:
            dxs.append(0.0)
            dys.append(0.0)
            das.append(0.0)
            dss.append(1.0)
            inlier_counts.append(0)
            continue
        n_in = int(inliers.sum()) if inliers is not None else len(p0)
        dx = float(mat[0, 2]) * inv_scale
        dy = float(mat[1, 2]) * inv_scale
        da = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
        ds = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
        # Guard against sudden RANSAC glitch spikes
        if abs(dx) > w0 * 0.15 or abs(dy) > h0 * 0.15 or abs(da) > 0.25 or not (0.85 <= ds <= 1.15):
            dx, dy, da, ds = 0.0, 0.0, 0.0, 1.0
            n_in = 0
        dxs.append(dx)
        dys.append(dy)
        das.append(da)
        dss.append(ds)
        inlier_counts.append(n_in)

    # Cumulative trajectory
    traj_x = np.cumsum(dxs)
    traj_y = np.cumsum(dys)
    traj_a = np.cumsum(das)
    sigma = min(6.0, max(1.5, n / 8.0))
    smooth_x = gaussian_filter1d(traj_x, sigma=sigma, mode="nearest")
    smooth_y = gaussian_filter1d(traj_y, sigma=sigma, mode="nearest")
    smooth_a = gaussian_filter1d(traj_a, sigma=sigma, mode="nearest")

    res_x = traj_x - smooth_x
    res_y = traj_y - smooth_y
    jitter_px = float(np.sqrt(np.mean(res_x ** 2 + res_y ** 2)))
    net_pan = float(traj_x[-1] - traj_x[0])
    net_tilt = float(traj_y[-1] - traj_y[0])
    net_zoom = float(np.prod(dss))
    step_mags = [math.hypot(x, y) for x, y in zip(dxs[1:], dys[1:])]
    mean_step = float(np.mean(step_mags)) if step_mags else 0.0

    # Motion classification preserving intentional moves
    if jitter_px >= 1.2 and abs(net_pan) < 0.04 * w0 and abs(net_tilt) < 0.04 * h0:
        m_class = "handheld_shake"
    elif abs(net_zoom - 1.0) >= 0.035:
        m_class = "push_pull"
    elif abs(net_pan) >= 0.04 * w0 and abs(net_pan) >= 1.5 * abs(net_tilt):
        m_class = "pan"
    elif abs(net_tilt) >= 0.04 * h0 and abs(net_tilt) >= 1.5 * abs(net_pan):
        m_class = "tilt"
    elif mean_step < 0.8 and jitter_px < 1.2:
        m_class = "static"
    else:
        m_class = "complex"

    return {
        "motion_class": m_class,
        "dx": dxs,
        "dy": dys,
        "da": das,
        "ds": dss,
        "traj_x": traj_x.tolist(),
        "traj_y": traj_y.tolist(),
        "traj_a": traj_a.tolist(),
        "smooth_x": smooth_x.tolist(),
        "smooth_y": smooth_y.tolist(),
        "smooth_a": smooth_a.tolist(),
        "inliers": inlier_counts,
        "mean_inliers": round(float(np.mean(inlier_counts[1:])), 2) if len(inlier_counts) > 1 else 0.0,
        "jitter_px": round(jitter_px, 4),
        "net_pan_px": round(net_pan, 2),
        "net_tilt_px": round(net_tilt, 2),
        "net_zoom_ratio": round(net_zoom, 4),
        "mean_step_px": round(mean_step, 3),
    }


def _apply_bounded_deflicker(
    frames_rgb: list[np.ndarray],
    *,
    max_gain_delta: float = 0.04,
    sigma_frames: float = 3.5,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    n = len(frames_rgb)
    if n < 4:
        return frames_rgb, {"applied": False, "skipped_reason": "too_few_frames", "flicker_before": 0.0, "flicker_after": 0.0}

    lumas = np.array(
        [
            float(np.mean((0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]) / 255.0))
            for f in frames_rgb
        ],
        dtype=np.float64,
    )
    flicker_before = float(np.std(np.diff(lumas, n=2)))
    if flicker_before < 0.0025:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "low_flicker_below_threshold",
            "flicker_before": round(flicker_before, 6),
            "flicker_after": round(flicker_before, 6),
            "max_gain_applied": 0.0,
        }

    target = gaussian_filter1d(lumas, sigma=min(sigma_frames, max(1.0, n / 6.0)), mode="nearest")
    gains = np.clip(target / np.maximum(lumas, 0.03), 1.0 - max_gain_delta, 1.0 + max_gain_delta)

    out: list[np.ndarray] = []
    after_lumas = []
    for f, g in zip(frames_rgb, gains):
        adj = np.clip(f.astype(np.float32) * float(g), 0.0, 255.0)
        u8 = np.rint(adj).astype(np.uint8)
        out.append(u8)
        after_lumas.append(float(np.mean((0.2126 * u8[..., 0] + 0.7152 * u8[..., 1] + 0.0722 * u8[..., 2]) / 255.0)))

    flicker_after = float(np.std(np.diff(np.array(after_lumas, dtype=np.float64), n=2)))
    if flicker_after >= flicker_before * 0.98:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "deflicker_no_improvement",
            "flicker_before": round(flicker_before, 6),
            "flicker_after": round(flicker_before, 6),
            "max_gain_applied": 0.0,
        }
    return out, {
        "applied": True,
        "skipped_reason": None,
        "flicker_before": round(flicker_before, 6),
        "flicker_after": round(flicker_after, 6),
        "max_gain_applied": round(float(np.max(np.abs(gains - 1.0))), 4),
    }


def _apply_motion_compensated_denoise(
    frames_rgb: list[np.ndarray],
    *,
    strength: float = 0.22,
    flow_max_edge: int = 360,
    diff_sigma: float = 16.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Anti-ghosting motion-compensated 3-frame temporal denoise using Farneback flow."""
    n = len(frames_rgb)
    w_cap = _clamp(strength, 0.0, 0.30)
    if n < 3 or w_cap <= 0.01:
        return frames_rgb, {"applied": False, "skipped_reason": "disabled_or_too_short", "strength": 0.0}

    cv2 = load_opencv()
    h, w = frames_rgb[0].shape[:2]
    scale = min(1.0, float(flow_max_edge) / float(max(h, w)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    scale_vec = np.array([w / float(sw), h / float(sh)], dtype=np.float32)

    grays_small = [
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
        for f in frames_rgb
    ]

    def _warp_neighbor(cur_g: np.ndarray, nbr_g: np.ndarray, nbr_rgb: np.ndarray) -> np.ndarray:
        flow = cv2.calcOpticalFlowFarneback(cur_g, nbr_g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow_full = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * scale_vec
        map_xy = grid + flow_full
        return cv2.remap(nbr_rgb, map_xy[..., 0], map_xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

    out: list[np.ndarray] = []
    for i in range(n):
        cur_f = frames_rgb[i].astype(np.float32)
        acc = cur_f.copy()
        w_sum = np.ones((h, w, 1), dtype=np.float32)
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                # Skip neighbor across sudden flash / scene discontinuity
                if float(cv2.absdiff(grays_small[i], grays_small[j]).mean()) > 32.0:
                    continue
                warped = _warp_neighbor(grays_small[i], grays_small[j], frames_rgb[j]).astype(np.float32)
                delta = np.max(np.abs(cur_f - warped), axis=2, keepdims=True)
                # Strict anti-ghosting gate: moving/disoccluded edges drop weight quickly to 0
                gate = np.exp(-((delta / float(diff_sigma)) ** 2))
                wt = (w_cap * 0.5) * gate
                acc += warped * wt
                w_sum += wt
        blended = np.clip(acc / w_sum, 0.0, 255.0)
        out.append(np.rint(blended).astype(np.uint8))

    return out, {"applied": True, "skipped_reason": None, "strength": round(w_cap, 4)}


def _apply_bounded_stabilize(
    frames_rgb: list[np.ndarray],
    motion: dict[str, Any],
    *,
    max_crop_ratio: float = 0.06,
    min_jitter_px: float = 0.9,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Stabilize high-frequency camera jitter while preserving intentional pans/tilts/zooms & zero black edges."""
    n = len(frames_rgb)
    jitter_before = float(motion.get("jitter_px", 0.0))
    if n < 5:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "too_few_frames",
            "crop_ratio": 0.0,
            "jitter_before_px": jitter_before,
            "jitter_after_px": jitter_before,
        }
    if float(motion.get("mean_inliers", 0.0)) < 8.0:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "insufficient_tracking_features",
            "crop_ratio": 0.0,
            "jitter_before_px": jitter_before,
            "jitter_after_px": jitter_before,
        }
    if jitter_before < min_jitter_px:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "jitter_below_threshold",
            "crop_ratio": 0.0,
            "jitter_before_px": jitter_before,
            "jitter_after_px": jitter_before,
        }

    h, w = frames_rgb[0].shape[:2]
    max_crop = _clamp(max_crop_ratio, 0.01, 0.10)
    # Correction = smooth_trajectory - raw_trajectory (removes high-freq jitter, keeps low-freq intentional pan/tilt!)
    corr_x = np.array(motion["smooth_x"], dtype=np.float64) - np.array(motion["traj_x"], dtype=np.float64)
    corr_y = np.array(motion["smooth_y"], dtype=np.float64) - np.array(motion["traj_y"], dtype=np.float64)
    corr_a = np.array(motion["smooth_a"], dtype=np.float64) - np.array(motion["traj_a"], dtype=np.float64)

    # Clamp translation & rotation strictly inside the allowed border budget so ZERO black borders appear!
    max_tx = w * max_crop * 0.42
    max_ty = h * max_crop * 0.42
    max_ang = min(0.025, max_crop * 0.35)
    corr_x = np.clip(corr_x, -max_tx, max_tx)
    corr_y = np.clip(corr_y, -max_ty, max_ty)
    corr_a = np.clip(corr_a, -max_ang, max_ang)

    # Compute exact uniform zoom factor needed to keep every corner inside the valid image rectangle
    req_x = float(np.max(np.abs(corr_x))) / float(w)
    req_y = float(np.max(np.abs(corr_y))) / float(h)
    req_rot = 0.5 * float(np.max(np.abs(corr_a))) * (max(w, h) / float(min(w, h)))
    margin = min(max_crop * 0.5, max(req_x, req_y) + req_rot + 0.004)
    zoom = 1.0 / max(0.88, 1.0 - 2.0 * margin)
    crop_ratio = round(1.0 - 1.0 / zoom, 4)

    cv2 = load_opencv()
    cx, cy = w * 0.5, h * 0.5
    out: list[np.ndarray] = []
    for i, frame in enumerate(frames_rgb):
        ang_deg = math.degrees(float(corr_a[i]))
        m = cv2.getRotationMatrix2D((cx, cy), ang_deg, zoom)
        m[0, 2] += float(corr_x[i]) * zoom
        m[1, 2] += float(corr_y[i]) * zoom
        warped = cv2.warpAffine(
            frame,
            m,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT101,
        )
        out.append(warped)

    # Measure actual post-stabilization jitter
    after_motion = estimate_clip_motion(out)
    jitter_after = float(after_motion["jitter_px"])
    if jitter_after >= jitter_before * 0.95:
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "stabilize_no_jitter_reduction",
            "crop_ratio": 0.0,
            "jitter_before_px": jitter_before,
            "jitter_after_px": jitter_before,
        }

    return out, {
        "applied": True,
        "skipped_reason": None,
        "crop_ratio": crop_ratio,
        "zoom_factor": round(zoom, 4),
        "jitter_before_px": jitter_before,
        "jitter_after_px": jitter_after,
        "zero_black_borders": True,
    }


def process_clip_temporal(
    frames_rgb: list[np.ndarray],
    v2_cfg: dict[str, Any],
    *,
    noise_sigma: float = 0.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Run P1.2 per-clip isolated temporal analysis + bounded deflicker/denoise/stabilization."""
    t_cfg = feature_dict(v2_cfg, "temporal")
    motion = estimate_clip_motion(frames_rgb)
    motion_public = {
        k: v
        for k, v in motion.items()
        if k not in ("dx", "dy", "da", "ds", "traj_x", "traj_y", "traj_a", "smooth_x", "smooth_y", "smooth_a", "inliers")
    }

    if not t_cfg.get("enabled", True):
        return frames_rgb, {
            "applied": False,
            "skipped_reason": "disabled_by_config",
            "motion": motion_public,
            "motion_class": motion["motion_class"],
            "deflicker": {"applied": False, "skipped_reason": "disabled_by_config"},
            "denoise": {"applied": False, "skipped_reason": "disabled_by_config"},
            "stabilize": {"applied": False, "skipped_reason": "disabled_by_config"},
            "crop_ratio": 0.0,
            "jitter_before_px": motion["jitter_px"],
            "jitter_after_px": motion["jitter_px"],
        }

    cur = frames_rgb
    sub_stages: list[str] = []

    # 1. Bounded Deflicker
    if t_cfg.get("deflicker", True) is not False:
        max_df = _clamp(float(t_cfg.get("max_deflicker_gain", 0.04)), 0.01, 0.06)
        cur, df_info = _apply_bounded_deflicker(cur, max_gain_delta=max_df)
        if df_info["applied"]:
            sub_stages.append("deflicker")
    else:
        df_info = {"applied": False, "skipped_reason": "disabled_by_config"}

    # 2. Bounded Motion-Compensated Temporal Denoise (only when noisy or explicitly forced)
    denoise_cfg = t_cfg.get("denoise", True)
    denoise_thresh = float(t_cfg.get("denoise_noise_threshold", 0.007))
    force_denoise = isinstance(denoise_cfg, dict) and bool(denoise_cfg.get("force", False))
    if denoise_cfg is not False and (force_denoise or noise_sigma >= denoise_thresh):
        dn_str = float(denoise_cfg.get("strength", 0.22)) if isinstance(denoise_cfg, dict) else float(t_cfg.get("denoise_strength", 0.22))
        cur, dn_info = _apply_motion_compensated_denoise(cur, strength=dn_str)
        if dn_info["applied"]:
            sub_stages.append("temporal_denoise")
    else:
        dn_info = {
            "applied": False,
            "skipped_reason": "disabled_by_config" if denoise_cfg is False else "noise_below_threshold",
            "strength": 0.0,
        }

    # 3. Bounded Stabilization (preserves intentional pan/tilt/push_pull)
    if t_cfg.get("stabilize", True) is not False:
        max_crop = _clamp(float(t_cfg.get("max_crop_ratio", 0.06)), 0.01, 0.10)
        min_jit = float(t_cfg.get("min_jitter_px", 0.9))
        cur, stab_info = _apply_bounded_stabilize(cur, motion, max_crop_ratio=max_crop, min_jitter_px=min_jit)
        if stab_info["applied"]:
            sub_stages.append("stabilize")
    else:
        stab_info = {
            "applied": False,
            "skipped_reason": "disabled_by_config",
            "crop_ratio": 0.0,
            "jitter_before_px": motion["jitter_px"],
            "jitter_after_px": motion["jitter_px"],
        }

    applied = bool(sub_stages)
    return cur, {
        "applied": applied,
        "skipped_reason": None if applied else "all_temporal_sub_stages_within_tolerance",
        "sub_stages": sub_stages,
        "motion": motion_public,
        "motion_class": motion["motion_class"],
        "deflicker": df_info,
        "denoise": dn_info,
        "stabilize": stab_info,
        "crop_ratio": float(stab_info.get("crop_ratio", 0.0)),
        "jitter_before_px": float(stab_info.get("jitter_before_px", motion["jitter_px"])),
        "jitter_after_px": float(stab_info.get("jitter_after_px", motion["jitter_px"])),
    }
