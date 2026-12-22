"""BT.709 color conform, linear-light scene auto-color matching (ASC CDL), and RTX-VSR hook.

Designed for Google Flow / Veo / Omni SDR clips whose raw MP4 containers often carry
hybrid color tags (smpte170m matrix + iec61966-2-1 sRGB transfer + bt709 primaries + tv range)
and suffer severe inter-shot exposure, milky black-floor, and white-balance drift.

Pure local Python (PyAV + NumPy + stdlib XML) + FFmpeg 9.0.2; zero external pip installs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any
import xml.etree.ElementTree as ET

import av
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_binary
from film_display_prep import PRESETS, build_optical_filtergraph_for_dims

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

BT709_ENCODE_ARGS: list[str] = [
    "-colorspace", "bt709",
    "-color_trc", "bt709",
    "-color_primaries", "bt709",
    "-color_range", "tv",
]

SLOPE_MIN, SLOPE_MAX = 0.82, 1.22
OFFSET_MIN, OFFSET_MAX = -0.045, 0.025
POWER_MIN, POWER_MAX = 0.85, 1.18
SAT_MIN, SAT_MAX = 0.88, 1.12

_ZSCALE_MATRIX_MAP: dict[str, str] = {
    "bt709": "709",
    "709": "709",
    "smpte170m": "170m",
    "170m": "170m",
    "bt470bg": "470bg",
    "470bg": "470bg",
    "fcc": "fcc",
    "smpte240m": "240m",
    "240m": "240m",
    "bt2020nc": "2020_ncl",
    "bt2020_ncl": "2020_ncl",
    "bt2020c": "2020_cl",
    "gbr": "gbr",
}

_ZSCALE_PRIMARIES_MAP: dict[str, str] = {
    "bt709": "709",
    "709": "709",
    "smpte170m": "170m",
    "170m": "170m",
    "bt470bg": "470bg",
    "470bg": "470bg",
    "bt470m": "470m",
    "470m": "470m",
    "smpte240m": "240m",
    "bt2020": "2020",
    "2020": "2020",
}

_ZSCALE_TRANSFER_MAP: dict[str, str] = {
    "bt709": "709",
    "709": "709",
    "iec61966-2-1": "iec61966-2-1",
    "srgb": "iec61966-2-1",
    "smpte170m": "601",
    "601": "601",
    "bt470m": "470m",
    "bt470bg": "470bg",
    "linear": "linear",
    "smpte2084": "smpte2084",
    "arib-std-b67": "arib-std-b67",
}

_ZSCALE_RANGE_MAP: dict[str, str] = {
    "tv": "limited",
    "mpeg": "limited",
    "limited": "limited",
    "pc": "full",
    "jpeg": "full",
    "full": "full",
}


def _extract_video_stream(probe_info: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(probe_info, dict):
        return {}
    streams = probe_info.get("streams")
    if isinstance(streams, list):
        for stream in streams:
            if isinstance(stream, dict) and stream.get("codec_type") == "video":
                return stream
        return streams[0] if streams and isinstance(streams[0], dict) else {}
    return probe_info


def probe_video_stream(path: Path, ffprobe_bin: Path | str | None = None) -> dict[str, Any]:
    """Probe primary video stream metadata via ffprobe."""
    if ffprobe_bin is None:
        cfg = load_config()
        ffprobe_bin = resolve_binary(cfg["ffprobe"], "ffprobe")
    res = subprocess.run(
        [
            str(ffprobe_bin), "-v", "error", "-select_streams", "v:0",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,pix_fmt,color_range,color_space,"
            "color_transfer,color_primaries,avg_frame_rate,r_frame_rate,nb_frames,duration",
            "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, check=False, creationflags=FLAGS,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({res.returncode}): {res.stderr.decode('utf-8', 'replace')[-2000:]}")
    data = json.loads(res.stdout.decode("utf-8", "replace"))
    stream = _extract_video_stream(data)
    if not stream:
        raise ValueError(f"No video stream found in {path}")
    if "duration" not in stream and isinstance(data.get("format"), dict) and "duration" in data["format"]:
        stream["duration"] = data["format"]["duration"]
    return stream


def build_bt709_conform_filter(probe_info: dict[str, Any] | None = None) -> str:
    """Return a verified FFmpeg 9.0.2 filter chain normalizing SDR / Flow hybrid tags to BT.709 TV.

    Handles Google Flow's hybrid ``smpte170m / iec61966-2-1 / bt709 / tv`` clips as well as
    untagged or PC-range SDR inputs, producing true Rec.709 TV limited-range ``yuv420p``
    frames with explicit ``setparams`` metadata.
    """
    stream = _extract_video_stream(probe_info)
    pix_fmt = str(stream.get("pix_fmt") or "").lower()
    raw_matrix = str(stream.get("color_space") or "").lower()
    raw_primaries = str(stream.get("color_primaries") or "").lower()
    raw_transfer = str(stream.get("color_transfer") or "").lower()
    raw_range = str(stream.get("color_range") or "").lower()

    in_matrix = _ZSCALE_MATRIX_MAP.get(raw_matrix, "709")
    in_primaries = _ZSCALE_PRIMARIES_MAP.get(raw_primaries, "709")
    if raw_transfer in _ZSCALE_TRANSFER_MAP:
        in_transfer = _ZSCALE_TRANSFER_MAP[raw_transfer]
    elif in_matrix in ("170m", "470bg"):
        in_transfer = "601"
    else:
        in_transfer = "709"

    if raw_range in _ZSCALE_RANGE_MAP:
        in_range = _ZSCALE_RANGE_MAP[raw_range]
    elif pix_fmt.startswith("yuvj"):
        in_range = "full"
    else:
        in_range = "limited"

    return (
        f"zscale=min={in_matrix}:tin={in_transfer}:pin={in_primaries}:rin={in_range}"
        f":m=709:t=709:p=709:r=limited,"
        "format=yuv420p,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    )


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.clip((x + 0.055) / 1.055, 0.0, 1.0), 2.4))


def _bt709_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x < 0.081, x / 4.5, np.power(np.clip((x + 0.099) / 1.099, 0.0, 1.0), 1.0 / 0.45))


def _apply_cdl_array(rgb: np.ndarray, cdl: dict[str, Any]) -> np.ndarray:
    """Apply exact ASC CDL v1.01 SOP + Rec.709 luminance saturation to [0,1] RGB array."""
    slope = np.asarray(cdl["slope"], dtype=np.float64)
    offset = np.asarray(cdl["offset"], dtype=np.float64)
    power = np.asarray(cdl["power"], dtype=np.float64)
    sat = float(cdl.get("saturation", 1.0))
    sop = np.power(np.clip(rgb.astype(np.float64) * slope + offset, 0.0, 1.0), power)
    if abs(sat - 1.0) >= 1e-6:
        luma = 0.2126 * sop[..., 0] + 0.7152 * sop[..., 1] + 0.0722 * sop[..., 2]
        sop = luma[..., None] + sat * (sop - luma[..., None])
    return np.clip(sop, 0.0, 1.0)


def _compute_rgb_stats(samples: list[np.ndarray], transfer: str = "iec61966-2-1") -> dict[str, Any]:
    """Compute robust display-working and linear-RGB tonal/WB statistics across sampled frames."""
    if not samples:
        raise ValueError("Cannot compute color stats from zero decoded frames")
    stacked = np.concatenate([s.reshape(-1, 3) for s in samples], axis=0).astype(np.float64)
    luma = 0.2126 * stacked[:, 0] + 0.7152 * stacked[:, 1] + 0.0722 * stacked[:, 2]
    p05, p10, med_y, p90, p95 = [float(v) for v in np.percentile(luma, [5, 10, 50, 90, 95])]

    # Neutral/valid midtone mask (excluding near-black shadows & clipped highlights) for stable WB ratio
    mid_mask = (luma >= 0.06) & (luma <= 0.92)
    wb_pixels = stacked[mid_mask] if int(mid_mask.sum()) >= 64 else stacked
    rgb_p50 = [float(v) for v in np.median(wb_pixels, axis=0)]
    r50, g50, b50 = rgb_p50
    rb_ratio = float(r50 / max(b50, 1e-3))
    gb_ratio = float(g50 / max(b50, 1e-3))

    lin = _srgb_to_linear(stacked) if transfer == "iec61966-2-1" else _bt709_to_linear(stacked)
    lin_p10 = [float(v) for v in np.percentile(lin, 10, axis=0)]
    lin_p50 = [float(v) for v in np.percentile(lin, 50, axis=0)]
    lin_p90 = [float(v) for v in np.percentile(lin, 90, axis=0)]

    # Mean chroma spread (for subtle saturation consistency diagnostics)
    chroma = float(np.median(np.max(wb_pixels, axis=1) - np.min(wb_pixels, axis=1)))

    return {
        "p05": round(p05, 5),
        "p10": round(p10, 5),
        "medY": round(med_y, 5),
        "p90": round(p90, 5),
        "p95": round(p95, 5),
        "rb_ratio": round(rb_ratio, 5),
        "gb_ratio": round(gb_ratio, 5),
        "chroma_med": round(chroma, 5),
        "rgb_p50": [round(v, 5) for v in rgb_p50],
        "linear_p10": [round(v, 5) for v in lin_p10],
        "linear_p50": [round(v, 5) for v in lin_p50],
        "linear_p90": [round(v, 5) for v in lin_p90],
    }


def _sample_clip_frames(
    path: Path,
    in_s: float = 0.0,
    out_s: float | None = None,
    sample_count: int = 7,
    color_roi: list[float] | None = None,
) -> tuple[list[np.ndarray], float, float, str]:
    """Decode evenly spaced RGB frames in [in_s, out_s] via PyAV (max edge 320px)."""
    if not path.is_file():
        raise FileNotFoundError(f"Video clip not found: {path}")
    samples: list[np.ndarray] = []
    transfer = "bt709"
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        # Inspect codec color transfer if available
        trc_val = getattr(vstream.codec_context, "color_trc", None)
        if trc_val in (13, "iec61966-2-1", "iec61966_2_1"):
            transfer = "iec61966-2-1"

        tb = vstream.time_base or Fraction(1, 1000)
        if vstream.duration is not None:
            clip_dur = float(vstream.duration * tb)
        elif container.duration is not None:
            clip_dur = float(container.duration / av.time_base)
        else:
            clip_dur = 0.0

        start_s = max(0.0, float(in_s))
        end_s = clip_dur if out_s is None else float(out_s)
        if clip_dur > 0:
            end_s = min(end_s, clip_dur)
        if end_s <= start_s:
            end_s = start_s + max(0.04, clip_dur)

        # Decode frames sequentially when window is short (<= 10s), else seek per timestamp
        span = max(1e-3, end_s - start_s)
        count = max(1, int(sample_count))
        if count == 1:
            targets = [start_s + 0.5 * span]
        else:
            # Sample inside [5%, 95%] of clip range to avoid cut-edge flash/fade frames
            targets = [start_s + span * (0.05 + 0.90 * i / (count - 1)) for i in range(count)]

        def _crop_and_resize(frame: av.VideoFrame) -> np.ndarray:
            w, h = frame.width, frame.height
            scale = min(1.0, 320.0 / max(w, h))
            rw = max(2, int(round(w * scale)))
            rh = max(2, int(round(h * scale)))
            arr = frame.to_ndarray(format="rgb24", width=rw, height=rh)
            if color_roi is not None:
                x0, y0, x1, y1 = color_roi
                ix0, iy0 = max(0, int(round(x0 * rw))), max(0, int(round(y0 * rh)))
                ix1, iy1 = min(rw, int(round(x1 * rw))), min(rh, int(round(y1 * rh)))
                if ix1 > ix0 and iy1 > iy0:
                    arr = arr[iy0:iy1, ix0:ix1]
            return arr.astype(np.float32) / 255.0

        if start_s > 0.5:
            try:
                container.seek(int(max(0.0, start_s - 0.25) / float(tb)), stream=vstream, backward=True, any_frame=False)
            except Exception:
                container.seek(0)

        target_idx = 0
        last_arr: np.ndarray | None = None
        last_ts = start_s
        for frame in container.decode(video=0):
            ts = float(frame.pts * tb) if frame.pts is not None else last_ts
            last_ts = ts
            if ts < start_s - 0.05:
                continue
            arr = _crop_and_resize(frame)
            last_arr = arr
            while target_idx < len(targets) and ts >= targets[target_idx] - 1e-4:
                samples.append(arr)
                target_idx += 1
            if target_idx >= len(targets) or ts > end_s + 0.05:
                break

        if not samples and last_arr is not None:
            samples.append(last_arr)
        elif not samples:
            container.seek(0)
            for frame in container.decode(video=0):
                samples.append(_crop_and_resize(frame))
                break

        actual_end = end_s if end_s > start_s else max(start_s + 0.04, last_ts)
    return samples, round(start_s, 4), round(actual_end, 4), transfer


def build_cdl_filter(cdl: dict[str, Any], *, keep_rgb12: bool = False) -> str:
    """Build an FFmpeg 9.0.2 12-bit planar RGB (`gbrp12le`) ASC CDL filter fragment.

    Uses ``lutrgb`` (4096-entry lookup table, zero banding, avoids 16-bit overflow) for
    exact ``pow(clip(x * slope + offset, 0, 1), power)`` plus ``colorchannelmixer`` for
    Rec.709 luminance-preserving saturation. Returns ``""`` for identity when
    ``keep_rgb12`` is False.
    """
    slope = [float(v) for v in cdl.get("slope", [1.0, 1.0, 1.0])]
    offset = [float(v) for v in cdl.get("offset", [0.0, 0.0, 0.0])]
    power = [float(v) for v in cdl.get("power", [1.0, 1.0, 1.0])]
    sat = float(cdl.get("saturation", 1.0))

    is_sop_identity = (
        all(abs(s - 1.0) < 1e-5 for s in slope)
        and all(abs(o) < 1e-5 for o in offset)
        and all(abs(p - 1.0) < 1e-5 for p in power)
    )
    is_sat_identity = abs(sat - 1.0) < 1e-4
    if is_sop_identity and is_sat_identity:
        return "format=gbrp12le" if keep_rgb12 else ""

    parts: list[str] = ["format=gbrp12le"]
    if not is_sop_identity:
        exprs = []
        for ch, s, o, p in zip(("r", "g", "b"), slope, offset, power):
            exprs.append(f"{ch}='4095*pow(clip(val/4095*{s:.6f}+({o:.6f}),0,1),{p:.6f})'")
        parts.append("lutrgb=" + ":".join(exprs))

    if not is_sat_identity:
        lr, lg, lb = 0.2126, 0.7152, 0.0722
        inv = 1.0 - sat
        rr = lr * inv + sat
        rg = lg * inv
        rb = lb * inv
        gr = lr * inv
        gg = lg * inv + sat
        gb = lb * inv
        br = lr * inv
        bg = lg * inv
        bb = lb * inv + sat
        parts.append(
            f"colorchannelmixer=rr={rr:.6f}:rg={rg:.6f}:rb={rb:.6f}"
            f":gr={gr:.6f}:gg={gg:.6f}:gb={gb:.6f}"
            f":br={br:.6f}:bg={bg:.6f}:bb={bb:.6f}"
        )

    if not keep_rgb12:
        parts.append("format=yuv420p")
        parts.append("setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")
    return ",".join(parts)


def _solve_clip_cdl(
    stats: dict[str, Any],
    scene_target: dict[str, Any],
    *,
    is_explicit_hero: bool = False,
    target_black_p05: float = 0.045,
) -> dict[str, Any]:
    """Compute bounded ASC CDL (slope, offset, power, saturation) matching a clip to its scene target.

    Solves SOP jointly so shadow grounding (offset) accounts for slope/power lift and
    per-channel WB slopes compensate for offset chromaticity shift.
    """
    p05 = float(stats["p05"])
    med_y = max(0.03, float(stats["medY"]))
    p90 = max(med_y + 0.02, float(stats["p90"]))
    r50, g50, b50 = [max(0.01, float(v)) for v in stats["rgb_p50"]]

    tgt_p05 = float(scene_target["p05"])
    tgt_med_y = max(0.05, float(scene_target["medY"]))
    tr, tg, tb = [max(0.01, float(v)) for v in scene_target["rgb_p50"]]
    y_tgt = max(0.02, 0.2126 * tr + 0.7152 * tg + 0.0722 * tb)
    y_clip = max(0.02, 0.2126 * r50 + 0.7152 * g50 + 0.0722 * b50)

    # Target post-CDL black floor for this clip
    if p05 > 0.09:
        desired_p05 = min(tgt_p05, max(target_black_p05, p05 * 0.60))
    elif p05 > tgt_p05 + 0.015:
        desired_p05 = tgt_p05 + 0.35 * (p05 - tgt_p05)
    elif p05 < 0.015 and tgt_p05 > 0.030:
        desired_p05 = min(0.030, p05 + 0.35 * (tgt_p05 - p05))
    else:
        desired_p05 = p05

    # Initial neutral offset estimate
    offset_base = _clamp((desired_p05 - p05) * 0.75, OFFSET_MIN, OFFSET_MAX)
    slope_y = 1.0
    power_y = 1.0

    # Two-pass coupled solve for (slope_y, offset_base, power_y)
    for _ in range(2):
        if is_explicit_hero:
            slope_y = 1.0
            if abs(offset_base) > 1e-4:
                m_after = _clamp(med_y + offset_base, 0.04, 0.94)
                power_y = _clamp(math.log(_clamp(med_y, 0.04, 0.94)) / math.log(m_after), 0.92, 1.08)
            else:
                power_y = 1.0
        else:
            est_mid = max(0.04, med_y + offset_base)
            exp_ratio = tgt_med_y / est_mid
            slope_y = _clamp(exp_ratio ** 0.55, 0.84, 1.20)
            if p90 * slope_y + offset_base > 0.955:
                safe_slope = (0.955 - offset_base) / max(p90, 0.1)
                slope_y = _clamp(min(slope_y, safe_slope), 0.84, 1.20)
            m_after = _clamp(med_y * slope_y + offset_base, 0.03, 0.94)
            raw_power = math.log(_clamp(tgt_med_y, 0.04, 0.92)) / math.log(m_after)
            power_y = _clamp(1.0 + 0.88 * (raw_power - 1.0), POWER_MIN, POWER_MAX)

        # Solve exact offset so (p05 * slope_y + offset)^power_y -> desired_p05
        # Only pull down if clip is milky (p05 > 0.085) or predicted shadow drifts too high
        pred_p05_no_off = max(1e-5, p05 * slope_y) ** power_y
        if p05 > 0.085 or pred_p05_no_off > max(0.085, desired_p05 + 0.015) or (p05 < 0.015 and desired_p05 > p05):
            exact_offset = (max(0.015, desired_p05) ** (1.0 / power_y)) - p05 * slope_y
            # Damp slightly on dark lifts so we never make a dark shot milky
            if exact_offset > 0 and p05 >= 0.020:
                exact_offset = 0.0
            offset_base = _clamp(exact_offset * 0.85, OFFSET_MIN, OFFSET_MAX)
        else:
            offset_base = 0.0

    # Anti-crush guard: never crush shadows below 0.015 unless source was already darker
    min_floor = min(0.015, p05 * 0.85)
    pred_p05 = max(0.0, p05 * slope_y + offset_base) ** power_y
    if pred_p05 < min_floor:
        needed_pre = min_floor ** (1.0 / power_y)
        offset_base = _clamp(needed_pre - p05 * slope_y, OFFSET_MIN, OFFSET_MAX)

    # Exact post-offset WB inversion: target chromaticity at achieved midtone luminance
    achieved_pre = _clamp(y_clip * slope_y + offset_base, 0.04, 0.94)
    achieved_y = achieved_pre ** power_y
    if is_explicit_hero:
        # Preserve hero's original chromaticity (compensate only for uniform offset shift)
        tgt_chroma_vec = [r50 / y_clip, g50 / y_clip, b50 / y_clip]
        wb_blend = 1.0
    else:
        # Blend clip chromaticity 80% toward scene target chromaticity (natural, no over-correction)
        wb_blend = 0.82
        tgt_chroma_vec = [
            (r50 / y_clip) * (1.0 - wb_blend) + (tr / y_tgt) * wb_blend,
            (g50 / y_clip) * (1.0 - wb_blend) + (tg / y_tgt) * wb_blend,
            (b50 / y_clip) * (1.0 - wb_blend) + (tb / y_tgt) * wb_blend,
        ]

    # Solve slope_c such that (c * slope_c + offset_base)^power_y == achieved_y * tgt_chroma_c
    raw_slopes = []
    for c_val, chroma_c in zip((r50, g50, b50), tgt_chroma_vec):
        desired_c_after = _clamp(achieved_y * chroma_c, 0.015, 0.96)
        desired_c_pre = desired_c_after ** (1.0 / power_y)
        s_c = (desired_c_pre - offset_base) / max(c_val, 0.01)
        raw_slopes.append(_clamp(s_c, SLOPE_MIN, SLOPE_MAX))

    # Re-center luminance of slope around slope_y so WB trim stays exposure-neutral
    slope_luma = 0.2126 * raw_slopes[0] + 0.7152 * raw_slopes[1] + 0.0722 * raw_slopes[2]
    if slope_luma > 1e-4:
        renorm = slope_y / slope_luma
        slope = [round(_clamp(s * renorm, SLOPE_MIN, SLOPE_MAX), 6) for s in raw_slopes]
    else:
        slope = [round(_clamp(slope_y, SLOPE_MIN, SLOPE_MAX), 6)] * 3

    offset = [round(offset_base, 6)] * 3
    power = [round(power_y, 6)] * 3

    # Subtle saturation alignment only if clip chroma strongly diverges from scene median
    tgt_chroma = float(scene_target.get("chroma_med", stats["chroma_med"]))
    clip_chroma = float(stats.get("chroma_med", tgt_chroma))
    if not is_explicit_hero and clip_chroma > 0.03 and tgt_chroma > 0.03:
        chroma_ratio = tgt_chroma / clip_chroma
        if abs(chroma_ratio - 1.0) > 0.18:
            sat = round(_clamp(1.0 + 0.30 * (chroma_ratio - 1.0), SAT_MIN, SAT_MAX), 6)
        else:
            sat = 1.0
    else:
        sat = 1.0

    return {
        "slope": slope,
        "offset": offset,
        "power": power,
        "saturation": sat,
    }


def analyze_sequence_color(
    clip_specs: list[dict[str, Any]],
    hero_policy: str = "median",
    target_black_p05: float = 0.045,
) -> dict[str, Any]:
    """Sample frames per clip via PyAV, compute per-scene bounded ASC CDL & FFmpeg filters."""
    if not isinstance(clip_specs, list) or not clip_specs:
        raise ValueError("clip_specs must be a nonempty list of clip dicts")
    if hero_policy not in ("median", "first"):
        raise ValueError(f"Unsupported hero_policy {hero_policy!r}; expected 'median' or 'first'")
    if not (0.005 <= float(target_black_p05) <= 0.15):
        raise ValueError("target_black_p05 must be in [0.005, 0.15]")

    decoded_entries: list[dict[str, Any]] = []
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, raw in enumerate(clip_specs):
        if not isinstance(raw, dict):
            raise ValueError(f"clip_specs[{idx}] must be a dict")
        raw_path = raw.get("path") or raw.get("src")
        if not raw_path:
            raise ValueError(f"clip_specs[{idx}] missing 'path' or 'src'")
        path = Path(raw_path).resolve()
        clip_id = str(raw.get("id") or raw.get("clip_id") or f"C{idx + 1:02d}")
        scene_id = str(raw.get("scene_id") or "SC01")
        in_s = float(raw.get("in_s", raw.get("in", 0.0)) or 0.0)
        out_raw = raw.get("out_s", raw.get("out", None))
        out_s = float(out_raw) if out_raw is not None else None
        sample_count = int(raw.get("sample_count", 7) or 7)
        color_roi = raw.get("color_roi")

        samples, actual_in, actual_out, transfer = _sample_clip_frames(
            path, in_s=in_s, out_s=out_s, sample_count=sample_count, color_roi=color_roi
        )
        stats_before = _compute_rgb_stats(samples, transfer=transfer)
        entry = {
            "index": idx,
            "id": clip_id,
            "scene_id": scene_id,
            "path": str(path),
            "in_s": actual_in,
            "out_s": actual_out,
            "is_hero": bool(raw.get("is_hero", False)),
            "transfer": transfer,
            "samples": samples,
            "stats_before": stats_before,
        }
        decoded_entries.append(entry)
        by_scene[scene_id].append(entry)

    scenes_summary: dict[str, Any] = {}
    clip_results: list[dict[str, Any]] = [None] * len(decoded_entries)  # type: ignore[list-item]

    for scene_id, members in by_scene.items():
        explicit_heroes = [m for m in members if m["is_hero"]]
        if explicit_heroes:
            hero = explicit_heroes[0]
            hero_is_explicit = True
        elif hero_policy == "first":
            hero = members[0]
            hero_is_explicit = False
        else:
            med_y_scene = float(np.median([m["stats_before"]["medY"] for m in members]))
            med_rb_scene = float(np.median([m["stats_before"]["rb_ratio"] for m in members]))
            med_gb_scene = float(np.median([m["stats_before"]["gb_ratio"] for m in members]))

            def _dist(m: dict[str, Any]) -> float:
                st = m["stats_before"]
                return (
                    abs(st["medY"] - med_y_scene) / 0.15
                    + abs(math.log(max(st["rb_ratio"], 1e-3) / max(med_rb_scene, 1e-3))) / 0.12
                    + abs(math.log(max(st["gb_ratio"], 1e-3) / max(med_gb_scene, 1e-3))) / 0.10
                )

            hero = min(members, key=_dist)
            hero_is_explicit = False

        # Compute scene color target: explicit hero anchors to hero; median policy uses robust scene median
        if hero_is_explicit or hero_policy == "first" or len(members) == 1:
            ref_st = hero["stats_before"]
            ref_med_y = float(ref_st["medY"])
            ref_p05_raw = float(ref_st["p05"])
            ref_rgb_p50 = list(ref_st["rgb_p50"])
            ref_rb = float(ref_st["rb_ratio"])
            ref_gb = float(ref_st["gb_ratio"])
            ref_chroma = float(ref_st["chroma_med"])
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

        # Ground milky scene shadows (p05 > 0.09) toward target_black_p05 without crushing dark scenes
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
        }

        before_med_ys, before_p05s, before_rbs = [], [], []
        after_med_ys, after_p05s, after_rbs = [], [], []

        for m in members:
            is_hero_flag = m["id"] == hero["id"]
            cdl = _solve_clip_cdl(
                m["stats_before"],
                scene_target,
                is_explicit_hero=(is_hero_flag and (hero_is_explicit or hero_policy == "first")),
                target_black_p05=target_black_p05,
            )
            transformed_samples = [_apply_cdl_array(arr, cdl) for arr in m["samples"]]
            stats_after = _compute_rgb_stats(transformed_samples, transfer=m["transfer"])
            ffmpeg_filter = build_cdl_filter(cdl, keep_rgb12=False)

            before_med_ys.append(m["stats_before"]["medY"])
            before_p05s.append(m["stats_before"]["p05"])
            before_rbs.append(m["stats_before"]["rb_ratio"])
            after_med_ys.append(stats_after["medY"])
            after_p05s.append(stats_after["p05"])
            after_rbs.append(stats_after["rb_ratio"])

            clip_results[m["index"]] = {
                "index": m["index"],
                "id": m["id"],
                "scene_id": scene_id,
                "path": m["path"],
                "in_s": m["in_s"],
                "out_s": m["out_s"],
                "is_hero": is_hero_flag,
                "stats_before": m["stats_before"],
                "stats_after": stats_after,
                "cdl": cdl,
                "ffmpeg_filter": ffmpeg_filter,
            }

        def _span(vals: list[float]) -> float:
            return round(max(vals) - min(vals), 5) if len(vals) > 1 else 0.0

        scenes_summary[scene_id] = {
            "hero_id": hero["id"],
            "clip_ids": [m["id"] for m in members],
            "target": scene_target,
            "variance_before": {
                "medY_span": _span(before_med_ys),
                "p05_span": _span(before_p05s),
                "p05_mean": round(float(np.mean(before_p05s)), 5),
                "rb_span": _span(before_rbs),
            },
            "variance_after": {
                "medY_span": _span(after_med_ys),
                "p05_span": _span(after_p05s),
                "p05_mean": round(float(np.mean(after_p05s)), 5),
                "rb_span": _span(after_rbs),
            },
        }

    return {
        "schema_version": "flow_color_analysis.v1",
        "hero_policy": hero_policy,
        "target_black_p05": float(target_black_p05),
        "scenes": scenes_summary,
        "clips": clip_results,
        "by_id": {c["id"]: c for c in clip_results},
    }


def write_asc_cdl(color_report: dict[str, Any], out_path: Path | str) -> Path:
    """Write standard ASC CDL v1.01 XML (`xmlns="urn:ASC:CDL:v1.01"`) for DaVinci Resolve."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clips = color_report.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("color_report must contain a nonempty 'clips' list")

    ns = "urn:ASC:CDL:v1.01"
    ET.register_namespace("", ns)
    root = ET.Element(f"{{{ns}}}ColorDecisionList")
    desc = ET.SubElement(root, f"{{{ns}}}Description")
    desc.text = (
        f"Flow Sequence Auto-Color Match (policy={color_report.get('hero_policy', 'median')}, "
        f"target_black_p05={color_report.get('target_black_p05', 0.045)})"
    )

    scenes = color_report.get("scenes") or {}
    for clip in clips:
        cdl = clip["cdl"]
        decision = ET.SubElement(root, f"{{{ns}}}ColorDecision")
        cc = ET.SubElement(decision, f"{{{ns}}}ColorCorrection", {"id": str(clip["id"])})
        scene_id = str(clip.get("scene_id") or "SC01")
        hero_id = scenes.get(scene_id, {}).get("hero_id", "")
        cdesc = ET.SubElement(cc, f"{{{ns}}}Description")
        cdesc.text = f"scene={scene_id} hero={hero_id} source={Path(clip['path']).name}"

        sop = ET.SubElement(cc, f"{{{ns}}}SOPNode")
        slope_el = ET.SubElement(sop, f"{{{ns}}}Slope")
        slope_el.text = " ".join(f"{float(v):.6f}" for v in cdl["slope"])
        offset_el = ET.SubElement(sop, f"{{{ns}}}Offset")
        offset_el.text = " ".join(f"{float(v):.6f}" for v in cdl["offset"])
        power_el = ET.SubElement(sop, f"{{{ns}}}Power")
        power_el.text = " ".join(f"{float(v):.6f}" for v in cdl["power"])

        sat_node = ET.SubElement(cc, f"{{{ns}}}SatNode")
        sat_el = ET.SubElement(sat_node, f"{{{ns}}}Saturation")
        sat_el.text = f"{float(cdl.get('saturation', 1.0)):.6f}"

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    out.write_bytes(xml_bytes + b"\n")
    return out


def upscale_clip_vsr(
    source: Path | str,
    output: Path | str,
    *,
    scale: float = 1.5,
    quality: str = "ULTRA",
    frames: int | None = None,
    port: int | None = None,
) -> dict[str, Any]:
    """Optional pre-optical NVIDIA RTX-VSR ULTRA upscale wrapping `scripts/run_rtx_vsr.py`.

    Only runs when explicitly invoked; preserves bit-identical stereo AAC via run_rtx_vsr.py.
    """
    src_path = Path(source).resolve(strict=True)
    out_path = Path(output).resolve()
    if frames is None:
        cfg = load_config()
        ffprobe = resolve_binary(cfg["ffprobe"], "ffprobe")
        res = subprocess.run(
            [
                str(ffprobe), "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames", "-of", "json", str(src_path),
            ],
            capture_output=True, check=False, creationflags=FLAGS,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffprobe frame count failed: {res.stderr.decode('utf-8', 'replace')[-1000:]}")
        frames = int(json.loads(res.stdout)["streams"][0]["nb_read_frames"])

    cmd = [
        sys.executable, "-B", "-X", "utf8", str(SCRIPT_DIR / "run_rtx_vsr.py"),
        "--source", str(src_path),
        "--output", str(out_path),
        "--frames", str(int(frames)),
        "--scale", str(float(scale)),
        "--quality", str(quality),
    ]
    if port is not None:
        cmd.extend(["--port", str(int(port))])

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=FLAGS)
    if proc.returncode != 0:
        raise RuntimeError(f"run_rtx_vsr.py failed ({proc.returncode}):\n{(proc.stdout + proc.stderr)[-3000:]}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else {"output": str(out_path), "frames": frames, "scale": scale}


def conform_video_bt709(
    input_path: Path,
    output_path: Path,
    *,
    cdl: dict[str, Any] | None = None,
    optical_preset: str | None = None,
    clean_veo: bool = False,
    crf: int = 15,
) -> dict[str, Any]:
    """Conform a single clip to BT.709 TV + optional ASC CDL + optional 12-bit optical prep."""
    cfg = load_config()
    ffmpeg = resolve_binary(cfg["ffmpeg"], "ffmpeg")
    ffprobe = resolve_binary(cfg["ffprobe"], "ffprobe")
    stream = probe_video_stream(input_path, ffprobe)
    width, height = int(stream["width"]), int(stream["height"])
    conform_vf = build_bt709_conform_filter(stream)
    cdl_vf = build_cdl_filter(cdl, keep_rgb12=False) if cdl else ""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    extra_inputs: list[str] = []
    mask_to_clean: Path | None = None

    if optical_preset:
        prefix = ",".join(part for part in (conform_vf, cdl_vf) if part)
        opt_fg, extra_inputs = build_optical_filtergraph_for_dims(
            width,
            height,
            optical_preset,
            clean_veo=clean_veo,
            in_label="pre_opt",
            mask_label="1:v",
            out_label="v_out",
            mask_dir=output_path.parent,
        )
        mask_to_clean = Path(extra_inputs[-1]) if extra_inputs else None
        fg = f"[0:v]{prefix}[pre_opt];\n{opt_fg}"
        filter_args = ["-filter_complex", fg, "-map", "[v_out]", "-map", "0:a?"]
    else:
        chain = ",".join(part for part in (conform_vf, cdl_vf) if part)
        filter_args = ["-vf", chain, "-map", "0:v:0", "-map", "0:a?"]

    try:
        res = subprocess.run(
            [
                str(ffmpeg), "-hide_banner", "-nostdin", "-y", "-xerror",
                "-hwaccel", "none", "-threads", "4",
                "-i", str(input_path),
                *extra_inputs,
                *filter_args,
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                *BT709_ENCODE_ARGS,
                "-c:a", "copy", "-movflags", "+faststart",
                str(output_path),
            ],
            capture_output=True, check=False, creationflags=FLAGS,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg conform failed ({res.returncode}): {res.stderr.decode('utf-8', 'replace')[-3000:]}")
    finally:
        if mask_to_clean is not None and mask_to_clean.parent == output_path.parent:
            mask_to_clean.unlink(missing_ok=True)

    probed_after = probe_video_stream(output_path, ffprobe)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "size": [width, height],
        "color_after": {
            "color_range": probed_after.get("color_range"),
            "color_space": probed_after.get("color_space"),
            "color_transfer": probed_after.get("color_transfer"),
            "color_primaries": probed_after.get("color_primaries"),
        },
        "optical_preset": optical_preset,
        "clean_veo": clean_veo,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conf = sub.add_parser("conform", help="Conform a Flow/SDR MP4 to canonical BT.709 TV (+ optional optical prep)")
    p_conf.add_argument("--input", type=Path, required=True)
    p_conf.add_argument("--output", type=Path, required=True)
    p_conf.add_argument("--preset", choices=tuple(PRESETS.keys()), default=None)
    p_conf.add_argument("--clean-veo", action="store_true")
    p_conf.add_argument("--crf", type=int, default=15)

    p_ana = sub.add_parser("analyze", help="Analyze sequence color & generate bounded ASC CDL JSON/XML")
    p_ana.add_argument("--clips", type=Path, required=True, help="JSON file containing a list of clip specs or {'clips': [...]}")
    p_ana.add_argument("--out-json", type=Path, default=None)
    p_ana.add_argument("--out-cdl", type=Path, default=None)
    p_ana.add_argument("--hero-policy", choices=("median", "first"), default="median")
    p_ana.add_argument("--target-black-p05", type=float, default=0.045)

    args = parser.parse_args(argv)
    if args.cmd == "conform":
        res = conform_video_bt709(
            args.input.resolve(strict=True),
            args.output,
            optical_preset=args.preset,
            clean_veo=args.clean_veo,
            crf=args.crf,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    raw = json.loads(args.clips.read_text(encoding="utf-8-sig"))
    clip_specs = raw["clips"] if isinstance(raw, dict) and "clips" in raw else raw
    base_dir = args.clips.resolve().parent
    resolved_specs = []
    for item in clip_specs:
        copy = dict(item)
        src = copy.get("path") or copy.get("src")
        if src and not Path(src).is_absolute():
            copy["path"] = str((base_dir / src).resolve())
        resolved_specs.append(copy)

    report = analyze_sequence_color(
        resolved_specs,
        hero_policy=args.hero_policy,
        target_black_p05=args.target_black_p05,
    )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_cdl:
        write_asc_cdl(report, args.out_cdl)
    print(json.dumps({"scenes": report["scenes"], "clip_count": len(report["clips"])}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
