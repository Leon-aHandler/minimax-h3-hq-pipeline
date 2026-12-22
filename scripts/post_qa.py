"""Automated commercial delivery technical QC and 4 visual/audio proof sheets.

Consumes canonical `edit_ir.json` (`schema_version: "flow_edit_ir.v1"`) and runs:
  1. Container/codec/BT.709 color-tag compliance + full-frame decode check (`ffprobe` + `ffmpeg`)
  2. Broadcast/web loudness (`ebur128`), true peak, digital clipping, phase, and cut-boundary dropout scan
  3. Visual defect detection (`blackdetect`, `freezedetect`) + per-shot linear-light color telemetry
     (`p05`, `medY`, `p95`, `R/B`, `hf_energy`) + optional Before-vs-After `--baseline` comparison
  4. Subtitle clean-vs-burn diff check + `9:16` bottom 22% platform UI safe-zone verification + CPS lint
  5. Optional blind ASR verification (`--asr`, reusing local SenseVoice if installed)
  6. Optional NLE round-trip structural validation (`--nle-dir`, calling `post_nle.validate_nle_exports`)

Generates 4 mandatory human-review proof sheets using pure `pi-H3` Python (PIL + numpy + scipy + av/FFmpeg):
  - `qa_before_after_100pct.png` (100% native-pixel split crops: Before/Raw vs Pro-Post)
  - `qa_color_match_sheet.jpg`   (ordered per-shot frames with p05/medY/R:B badges + safe-zone guides)
  - `qa_junctions.jpg`           (before-cut / after-cut boundary strip for every edit cut)
  - `qa_audio_timeline.png`      (waveform, cut markers, EBU R128 curve, per-shot LUFS bars, 4-stem lanes)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import signal

try:
    import av  # type: ignore
except ImportError:
    av = None

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_binary
import post_nle as nle_export

CFG = load_config()
FFMPEG = resolve_binary(CFG["ffmpeg"], "ffmpeg")
FFPROBE = resolve_binary(CFG["ffprobe"], "ffprobe")
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NULL_SINK = "NUL" if os.name == "nt" else "/dev/null"


def _is_slate_clip(clip: dict[str, Any]) -> bool:
    scene = str(clip.get("scene_id") or "").strip().upper()
    cid = str(clip.get("id") or "").strip().upper()
    return scene == "SLATE" or cid in ("TITLE_CARD", "END_CARD")


def _format_transition(tr: Any) -> str:
    if isinstance(tr, dict):
        t = str(tr.get("type") or "cut")
        f = int(tr.get("frames") or 0)
        return f"{t}({f}f)" if (t != "cut" and f > 0) else t
    return str(tr or "cut")


def _pcm_rms_db(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return -120.0
    val = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
    return -120.0 if val <= 1e-6 else round(20.0 * math.log10(val), 2)


def _resolve_ir_path(raw: str | Path | None, base_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw))
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


def _load_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(str(CFG.get("font") or "")),
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]
    for path in candidates:
        if path and str(path) and path.is_file():
            try:
                return ImageFont.truetype(str(path), size_px)
            except OSError:
                continue
    return ImageFont.load_default()


def _run(cmd: list[str | Path], *, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    res = subprocess.run(
        [str(c) for c in cmd],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        creationflags=FLAGS,
    )
    if check and res.returncode != 0:
        err = res.stderr.decode("utf-8", "replace")[-4000:]
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd[0]}\n{err}")
    return res


def probe_media(path: Path, *, count_frames: bool = True) -> dict[str, Any]:
    cmd: list[str | Path] = [
        FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json",
    ]
    if count_frames:
        cmd.append("-count_frames")
    cmd.append(path)
    out = _run(cmd).stdout
    return json.loads(out.decode("utf-8", "replace"))


def _get_streams(info: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    streams = info.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return v, a


def _srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    x = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _frame_telemetry(img: Image.Image) -> dict[str, float]:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    lin = _srgb_to_linear(rgb)
    # BT.709 linear luma & gamma-encoded luma
    luma_gamma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0
    luma_lin = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    p05, med_y, p95 = np.percentile(luma_gamma, [5, 50, 95]).tolist()
    lin_p05, lin_p50, lin_p95 = np.percentile(luma_lin, [5, 50, 95]).tolist()

    # Neutral/midtone color ratios avoiding dead black & clipped highlights
    mask = (luma_gamma > 0.06) & (luma_gamma < 0.94)
    if mask.mean() < 0.05:
        mask = np.ones_like(luma_gamma, dtype=bool)
    r_m = float(np.mean(lin[..., 0][mask])) + 1e-5
    g_m = float(np.mean(lin[..., 1][mask])) + 1e-5
    b_m = float(np.mean(lin[..., 2][mask])) + 1e-5

    # High-frequency Laplacian energy (anti-oversharpen / clay sanity check)
    gray = luma_gamma
    if gray.shape[0] > 4 and gray.shape[1] > 4:
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        hf_energy = float(np.sqrt(np.mean(lap * lap)))
    else:
        hf_energy = 0.0

    return {
        "p05": round(float(p05), 4),
        "medY": round(float(med_y), 4),
        "p95": round(float(p95), 4),
        "lin_p05": round(float(lin_p05), 4),
        "lin_medY": round(float(lin_p50), 4),
        "lin_p95": round(float(lin_p95), 4),
        "rb_ratio": round(r_m / b_m, 4),
        "gb_ratio": round(g_m / b_m, 4),
        "hf_energy": round(hf_energy, 5),
    }


def extract_frames(path: Path, frame_indices: list[int]) -> dict[int, Image.Image]:
    """Extract exact 0-based video frames using PyAV (fast) with FFmpeg rawvideo fallback."""
    wanted = sorted({max(0, int(i)) for i in frame_indices})
    if not wanted:
        return {}
    wanted_set = set(wanted)
    max_idx = wanted[-1]
    result: dict[int, Image.Image] = {}

    if av is not None:
        try:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for idx, frame in enumerate(container.decode(stream)):
                    if idx in wanted_set:
                        result[idx] = frame.to_image().convert("RGB")
                        if len(result) == len(wanted_set):
                            break
                    if idx >= max_idx:
                        break
            if len(result) == len(wanted_set):
                return result
        except Exception:
            result.clear()

    # FFmpeg deterministic fallback
    info = probe_media(path, count_frames=False)
    v, _ = _get_streams(info)
    if v is None:
        return {}
    w, h = int(v["width"]), int(v["height"])
    expr = "+".join(f"eq(n\\,{i})" for i in wanted)
    raw = _run([
        FFMPEG, "-hide_banner", "-v", "error", "-nostdin", "-threads", "2",
        "-i", path, "-map", "0:v:0", "-an",
        "-vf", f"select='{expr}'", "-fps_mode", "passthrough",
        "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]).stdout
    stride = w * h * 3
    count = min(len(wanted), len(raw) // stride) if stride > 0 else 0
    for i in range(count):
        result[wanted[i]] = Image.frombytes("RGB", (w, h), raw[i * stride:(i + 1) * stride])
    return result


def extract_frame_at_time(path: Path, time_s: float) -> Image.Image | None:
    """Extract a single RGB frame at timestamp `time_s` (for arbitrary-fps source clips)."""
    t = max(0.0, float(time_s))
    info = probe_media(path, count_frames=False)
    v, _ = _get_streams(info)
    if v is None:
        return None
    w, h = int(v["width"]), int(v["height"])
    raw = _run([
        FFMPEG, "-hide_banner", "-v", "error", "-nostdin",
        "-ss", f"{t:.4f}", "-i", path, "-map", "0:v:0", "-an",
        "-frames:v", "1", "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ], check=False).stdout
    stride = w * h * 3
    if len(raw) < stride:
        raw = _run([
            FFMPEG, "-hide_banner", "-v", "error", "-nostdin",
            "-i", path, "-map", "0:v:0", "-an",
            "-frames:v", "1", "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ], check=False).stdout
    if len(raw) < stride:
        return None
    return Image.frombytes("RGB", (w, h), raw[:stride])


def decode_pcm_stereo_48k(path: Path) -> np.ndarray:
    """Decode audio stream to float32 numpy array of shape (N, 2) at 48 kHz."""
    res = _run([
        FFMPEG, "-hide_banner", "-v", "error", "-nostdin",
        "-i", path, "-map", "0:a:0", "-vn",
        "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", "-f", "f32le", "-",
    ], check=False)
    if res.returncode != 0 or not res.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.frombuffer(res.stdout, dtype="<f4")
    n = len(arr) // 2
    return arr[:n * 2].reshape(n, 2).copy()


def bs1770_integrated_lufs(pcm: np.ndarray, sr: int = 48000) -> float | None:
    """Fast ITU-R BS.1770-4 K-weighted gated integrated LUFS on stereo float PCM."""
    if pcm.shape[0] < int(sr * 0.1):
        return None
    x = pcm.astype(np.float64)
    if x.ndim == 1:
        x = x[:, None]
    # Stage 1: pre-filter high-shelf (+4 dB above ~1.5 kHz, exact 48 kHz BS.1770-4 coefficients)
    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585])
    # Stage 2: RLB high-pass (~38 Hz, exact 48 kHz BS.1770-4 coefficients)
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621])
    y = signal.lfilter(b1, a1, x, axis=0)
    y = signal.lfilter(b2, a2, y, axis=0)

    win = int(round(0.4 * sr))
    step = int(round(0.1 * sr))
    if y.shape[0] < win:
        ms = float(np.sum(np.mean(y * y, axis=0)))
        return -70.0 if ms <= 1e-12 else float(-0.691 + 10.0 * math.log10(ms))

    blocks = []
    for start in range(0, y.shape[0] - win + 1, step):
        seg = y[start:start + win]
        z = float(np.sum(np.mean(seg * seg, axis=0)))
        blocks.append(z)
    arr = np.array(blocks, dtype=np.float64)
    l_j = np.where(arr > 1e-12, -0.691 + 10.0 * np.log10(np.maximum(arr, 1e-12)), -120.0)
    above_abs = arr[l_j > -70.0]
    if above_abs.size == 0:
        return -70.0
    rel_thresh = -0.691 + 10.0 * math.log10(float(np.mean(above_abs))) - 10.0
    gated = arr[(l_j > -70.0) & (l_j > rel_thresh)]
    if gated.size == 0:
        gated = above_abs
    return round(float(-0.691 + 10.0 * math.log10(float(np.mean(gated)))), 2)


def measure_ebur128(path: Path) -> dict[str, Any]:
    """Run FFmpeg `ebur128=peak=true` and parse summary + 100ms time series."""
    res = _run([
        FFMPEG, "-hide_banner", "-nostdin", "-i", path, "-map", "0:a:0", "-vn",
        "-af", "ebur128=peak=true:framelog=info", "-f", "null", NULL_SINK,
    ], check=False)
    stderr = res.stderr.decode("utf-8", "replace")

    series: list[tuple[float, float, float]] = []
    for m in re.finditer(
        r"t:\s*([\d.]+)\s+TARGET:[^M]*M:\s*(-?[\d.]+)\s+S:\s*(-?[\d.]+)", stderr
    ):
        series.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))

    summary_idx = stderr.rfind("Summary:")
    tail = stderr[summary_idx:] if summary_idx != -1 else stderr
    i_match = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", tail)
    lra_match = re.search(r"LRA:\s*(-?[\d.]+)\s*LU", tail)
    tp_match = re.search(r"Peak:\s*(-?[\d.]+)\s*dBFS", tail)

    return {
        "integrated_lufs": float(i_match.group(1)) if i_match else None,
        "lra_lu": float(lra_match.group(1)) if lra_match else None,
        "true_peak_dbtp": float(tp_match.group(1)) if tp_match else None,
        "series": series,
    }


def detect_silence_and_visual_defects(path: Path) -> dict[str, Any]:
    """Run blackdetect, freezedetect, and silencedetect."""
    v_res = _run([
        FFMPEG, "-hide_banner", "-nostdin", "-i", path, "-map", "0:v:0", "-an",
        "-vf", "blackdetect=d=0.12:pix_th=0.05,freezedetect=n=-55dB:d=0.45",
        "-f", "null", NULL_SINK,
    ], check=False).stderr.decode("utf-8", "replace")

    blacks = [
        {"start_s": float(m.group(1)), "end_s": float(m.group(2)), "duration_s": float(m.group(3))}
        for m in re.finditer(r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)", v_res)
    ]
    freezes: list[dict[str, float]] = []
    cur_start: float | None = None
    for line in v_res.splitlines():
        ms = re.search(r"freeze_start:\s*([\d.]+)", line)
        if ms:
            cur_start = float(ms.group(1))
        me = re.search(r"freeze_end:\s*([\d.]+)", line)
        if me and cur_start is not None:
            end_s = float(me.group(1))
            freezes.append({"start_s": cur_start, "end_s": end_s, "duration_s": round(end_s - cur_start, 3)})
            cur_start = None

    a_res = _run([
        FFMPEG, "-hide_banner", "-nostdin", "-i", path, "-map", "0:a:0", "-vn",
        "-af", "silencedetect=noise=-48dB:d=0.35", "-f", "null", NULL_SINK,
    ], check=False).stderr.decode("utf-8", "replace")
    silences: list[dict[str, float]] = []
    s_start: float | None = None
    for line in a_res.splitlines():
        ms = re.search(r"silence_start:\s*([\d.]+)", line)
        if ms:
            s_start = float(ms.group(1))
        me = re.search(r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if me and s_start is not None:
            silences.append({
                "start_s": s_start,
                "end_s": float(me.group(1)),
                "duration_s": float(me.group(2)),
            })
            s_start = None

    return {"black_events": blacks, "freeze_events": freezes, "silence_events": silences}


def scan_cut_dropouts(
    pcm: np.ndarray,
    cut_times_s: list[float],
    sr: int = 48000,
    audio_vacuums: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Detect audible fade-to-silence dropouts right on video edit boundaries."""
    vacuums = audio_vacuums or []
    n = pcm.shape[0]
    mono = np.mean(pcm, axis=1) if pcm.ndim == 2 and pcm.shape[1] > 0 else pcm
    results: list[dict[str, Any]] = []

    def rms_db(a: int, b: int) -> float:
        a_c = max(0, min(n, a))
        b_c = max(a_c, min(n, b))
        if b_c - a_c < 8:
            return -120.0
        val = float(np.sqrt(np.mean(mono[a_c:b_c].astype(np.float64) ** 2)))
        return -120.0 if val <= 1e-6 else 20.0 * math.log10(val)

    for idx, t in enumerate(cut_times_s, 1):
        in_vacuum = any(vs - 0.05 <= t <= ve + 0.05 for vs, ve in vacuums)
        c = int(round(t * sr))
        # Slide a 3ms window across +/-15ms around the cut (16+ dB on legacy 7.5ms fade-to-silence vs ~1.4 dB on equal-power xfade)
        half_win = max(8, int(0.0015 * sr))
        step = max(1, int(0.0005 * sr))
        search_r = int(0.015 * sr)
        center_db = min(
            rms_db(pos - half_win, pos + half_win)
            for pos in range(c - search_r, c + search_r + 1, step)
        )
        left_db = rms_db(c - int(0.080 * sr), c - int(0.020 * sr))
        right_db = rms_db(c + int(0.020 * sr), c + int(0.080 * sr))
        neighbor_min = min(left_db, right_db)
        dip_db = round(neighbor_min - center_db, 2)
        dropout = (not in_vacuum) and (neighbor_min > -48.0) and (dip_db > 14.0)
        results.append({
            "cut_index": idx,
            "time_s": round(t, 4),
            "left_db": round(left_db, 2),
            "center_db": round(center_db, 2),
            "right_db": round(right_db, 2),
            "dip_db": dip_db,
            "in_audio_vacuum": in_vacuum,
            "dropout_detected": dropout,
        })
    return results


def _find_best_contrast_crop(img: Image.Image, crop_w: int, crop_h: int) -> tuple[int, int, int, int]:
    w, h = img.size
    cw = min(crop_w, w)
    ch = min(crop_h, h)
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    step_x = max(16, (w - cw) // 8) if w > cw else 1
    step_y = max(16, (h - ch) // 8) if h > ch else 1
    best_score = -1.0
    best_box = (max(0, (w - cw) // 2), max(0, (h - ch) // 2), max(0, (w - cw) // 2) + cw, max(0, (h - ch) // 2) + ch)
    for y in range(0, max(1, h - ch + 1), step_y):
        for x in range(0, max(1, w - cw + 1), step_x):
            patch = arr[y:y + ch, x:x + cw]
            score = float(np.std(patch))
            if score > best_score:
                best_score = score
                best_box = (x, y, x + cw, y + ch)
    return best_box


def _upper_center_crop(img: Image.Image, crop_w: int, crop_h: int) -> tuple[int, int, int, int]:
    w, h = img.size
    cw = min(crop_w, w)
    ch = min(crop_h, h)
    cx = w // 2
    cy = int(h * 0.34)
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return (x0, y0, x0 + cw, y0 + ch)


def render_before_after_100pct(
    out_path: Path,
    edit_ir: dict[str, Any],
    base_dir: Path,
    after_path: Path,
    baseline_path: Path | None,
    shot_metrics: list[dict[str, Any]],
    *,
    baseline_aligned: bool = True,
) -> Path:
    """Render 100% native-pixel split crops (Before/Raw vs Pro-Post) on up to 4 content shots."""
    fps = int(edit_ir.get("fps", 24))
    w = int(edit_ir["width"])
    h = int(edit_ir["height"])
    clips = list(edit_ir.get("clips") or [])
    if not clips:
        raise ValueError("No clips to render before/after sheet")

    # Exclude SLATE (TITLE_CARD / END_CARD) clips unless timeline contains only slates
    content_indices = [i for i, c in enumerate(clips) if not _is_slate_clip(c)]
    pool = content_indices if content_indices else list(range(len(clips)))
    if len(pool) <= 4:
        picked_indices = pool
    else:
        picked_indices = sorted({pool[round(i * (len(pool) - 1) / 3)] for i in range(4)})

    mid_frames = [
        int(clips[i]["timeline_in_frames"]) + int(clips[i]["timeline_duration_frames"]) // 2
        for i in picked_indices
    ]
    after_imgs = extract_frames(after_path, mid_frames)
    use_baseline_frames = bool(baseline_path and baseline_path.is_file() and baseline_aligned)
    baseline_imgs = extract_frames(baseline_path, mid_frames) if use_baseline_frames else {}

    crop_w = min(w, min(260, max(96, w // 3)))
    crop_h = min(h, min(220, max(96, h // 4)))
    tile_w = max(crop_w, 224)
    pad = 16
    pair_gap = 28
    row_header = 28
    row_footer = 38
    pair_w = tile_w * 2 + pad
    canvas_w = pad + pair_w * 2 + pair_gap + pad
    header_h = 62
    row_h = row_header + crop_h + row_footer + pad
    canvas_h = header_h + len(picked_indices) * row_h + pad

    sheet = Image.new("RGB", (canvas_w, canvas_h), "#11141c")
    draw = ImageDraw.Draw(sheet)
    title_font = _load_font(19)
    sub_font = _load_font(13)
    small_font = _load_font(12)

    if use_baseline_frames:
        before_label = "BEFORE (Aligned Baseline)"
    elif baseline_path and baseline_path.is_file():
        before_label = "BEFORE (Matched Raw Source; baseline duration differs)"
    else:
        before_label = "BEFORE (Matched Raw Source)"
    draw.text((pad, 10), f"100% Native-Pixel QA  |  {w}x{h} @ {fps}fps", fill="#f3f5fa", font=title_font)
    draw.text((pad, 36), f"{before_label}   vs   AFTER (Delivered Master)", fill="#a8b6cc", font=sub_font)

    for row_i, clip_idx in enumerate(picked_indices):
        c = clips[clip_idx]
        mf = mid_frames[row_i]
        after_im = after_imgs.get(mf)
        if after_im is None:
            continue
        before_im = baseline_imgs.get(mf) if use_baseline_frames else None
        before_note = "baseline"
        if before_im is None:
            src_p = _resolve_ir_path(c.get("source_path"), base_dir)
            if src_p and src_p.is_file():
                src_in = int(c.get("src_in_frames", 0))
                src_out = int(c.get("src_out_frames", src_in + int(c.get("timeline_duration_frames", 24))))
                src_mid_s = (src_in + max(1, src_out - src_in) // 2) / fps
                before_im = extract_frame_at_time(src_p, src_mid_s)
                before_note = "raw"
        if before_im is None:
            before_im = after_im
            before_note = "self"
        if before_im.size != after_im.size:
            before_im = before_im.resize(after_im.size, Image.Resampling.LANCZOS)
            before_note += "*"

        roi_a = _upper_center_crop(after_im, crop_w, crop_h)
        roi_b = _find_best_contrast_crop(after_im, crop_w, crop_h)
        y0 = header_h + row_i * row_h
        cid = c.get("id", f"S{clip_idx + 1:02d}")
        origin = c.get("origin") or {}
        engine = origin.get("video_override", origin).get("engine")
        if engine:
            cid = f"{cid} / {engine.upper()}"
        scene = c.get("scene_id", "SC01")
        draw.text(
            (pad, y0 + 4),
            f"{cid} [{scene}]  F{mf:04d} ({mf / fps:.2f}s)  |  Left: Subject ROI  |  Right: High-Contrast ROI",
            fill="#9ecbff",
            font=sub_font,
        )

        for pair_idx, (roi_name, box) in enumerate((("Subject", roi_a), ("Contrast", roi_b))):
            bx = pad + pair_idx * (pair_w + pair_gap)
            ax = bx + tile_w + pad
            by = y0 + row_header
            b_crop = before_im.crop(box)
            a_crop = after_im.crop(box)
            bm = _frame_telemetry(b_crop)
            am = _frame_telemetry(a_crop)

            sheet.paste(b_crop, (bx, by))
            sheet.paste(a_crop, (ax, by))
            draw.rectangle([bx, by, bx + b_crop.width - 1, by + b_crop.height - 1], outline="#d99a4e", width=1)
            draw.rectangle([ax, by, ax + a_crop.width - 1, by + a_crop.height - 1], outline="#4ec9b0", width=1)
            draw.text((bx + 2, by + crop_h + 4), f"BEFORE ({before_note})", fill="#e2b980", font=small_font)
            draw.text((bx + 2, by + crop_h + 20), f"p05={bm['p05']:.3f}  Y={bm['medY']:.2f}  R/B={bm['rb_ratio']:.2f}", fill="#c9a574", font=small_font)
            draw.text((ax + 2, by + crop_h + 4), f"AFTER ({roi_name} 100%)", fill="#7de3cf", font=small_font)
            draw.text((ax + 2, by + crop_h + 20), f"p05={am['p05']:.3f}  Y={am['medY']:.2f}  R/B={am['rb_ratio']:.2f}", fill="#6cc8b7", font=small_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def render_color_match_sheet(
    out_path: Path,
    edit_ir: dict[str, Any],
    after_path: Path,
    shot_metrics: list[dict[str, Any]],
) -> Path:
    """Render ordered per-shot color-match contact sheet with telemetry & safe-zone overlays."""
    fps = int(edit_ir.get("fps", 24))
    w, h = int(edit_ir["width"]), int(edit_ir["height"])
    clips = list(edit_ir.get("clips") or [])
    mid_frames = [int(c["timeline_in_frames"]) + int(c["timeline_duration_frames"]) // 2 for c in clips]
    imgs = extract_frames(after_path, mid_frames)

    max_cols = 4 if h >= w else 3
    cols = max(1, min(max_cols, len(clips)))
    thumb_w = 270 if h >= w else 380
    thumb_h = max(120, round(thumb_w * h / w))
    rows = max(1, math.ceil(len(clips) / cols))
    pad = 14
    meta_h = 42
    header_h = 62
    cell_w = thumb_w + pad
    cell_h = thumb_h + meta_h + pad
    board_w = max(560, cols * cell_w + pad)
    board = Image.new("RGB", (board_w, header_h + rows * cell_h + pad), "#12151e")
    draw = ImageDraw.Draw(board)
    title_font = _load_font(18)
    sub_font = _load_font(13)
    small_font = _load_font(12)

    guide_note = "Guides: 9:16 bottom 22% (amber), top 14% & right 15% (blue)" if h > w else "Guides: 2.39:1 scope (amber) + 9:16 center safe (cyan)"
    draw.text((pad, 10), f"Shot-to-Shot Color Match & Safe-Zone Sheet  ({len(clips)} shots)", fill="#f2f4f8", font=title_font)
    draw.text((pad, 36), guide_note, fill="#a8b6cc", font=sub_font)

    for idx, c in enumerate(clips):
        r, col = divmod(idx, cols)
        x = pad + col * cell_w
        y = header_h + r * cell_h
        im = imgs.get(mid_frames[idx])
        if im is None:
            continue
        thumb = im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        board.paste(thumb, (x, y))

        # Safe-zone guide overlays
        if h > w:
            y_bot = y + int(thumb_h * 0.78)
            y_top = y + int(thumb_h * 0.14)
            x_right = x + int(thumb_w * 0.85)
            draw.line([(x, y_bot), (x + thumb_w, y_bot)], fill="#f5a623", width=2)
            draw.line([(x, y_top), (x + thumb_w, y_top)], fill="#4da6ff", width=1)
            draw.line([(x_right, y), (x_right, y + thumb_h)], fill="#4da6ff", width=1)
        else:
            scope_h = int(thumb_w / 2.39)
            bar = max(0, (thumb_h - scope_h) // 2)
            draw.line([(x, y + bar), (x + thumb_w, y + bar)], fill="#f5a623", width=1)
            draw.line([(x, y + thumb_h - bar), (x + thumb_w, y + thumb_h - bar)], fill="#f5a623", width=1)
            v_w = int(thumb_h * 9 / 16)
            v_pad = max(0, (thumb_w - v_w) // 2)
            draw.rectangle([x + v_pad, y, x + thumb_w - v_pad, y + thumb_h], outline="#4ec9b0", width=1)

        m = shot_metrics[idx] if idx < len(shot_metrics) else {}
        p05 = m.get("p05", 0.0)
        med_y = m.get("medY", 0.0)
        rb = m.get("rb_ratio", 1.0)
        dur_s = int(c["timeline_duration_frames"]) / fps
        if _is_slate_clip(c):
            badge_color = "#8fa3bf"
            badge_txt = f"SLATE  p05={p05:.3f}  medY={med_y:.3f}"
        else:
            badge_color = "#7ce0c3" if 0.012 <= p05 <= 0.10 else "#f5b041"
            badge_txt = f"p05={p05:.3f}  medY={med_y:.3f}  R/B={rb:.2f}"
        draw.rectangle([x, y + thumb_h, x + thumb_w, y + thumb_h + meta_h], fill="#1b202d")
        draw.text(
            (x + 6, y + thumb_h + 4),
            f"{c.get('id', f'S{idx+1:02d}')} [{c.get('scene_id', 'SC01')}]  {dur_s:.2f}s ({c['timeline_duration_frames']}f)",
            fill="#eef2f9",
            font=small_font,
        )
        draw.text((x + 6, y + thumb_h + 22), badge_txt, fill=badge_color, font=small_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)
    return out_path


def render_junctions_sheet(
    out_path: Path,
    edit_ir: dict[str, Any],
    master_path: Path,
    cut_dropouts: list[dict[str, Any]],
) -> Path:
    """Render before-cut / after-cut visual boundary strip for every cut point."""
    fps = int(edit_ir.get("fps", 24))
    w, h = int(edit_ir["width"]), int(edit_ir["height"])
    clips = list(edit_ir.get("clips") or [])
    cuts = [c for c in clips[1:] if int(c["timeline_in_frames"]) > 0][:20]

    thumb_w = 220 if h >= w else 320
    thumb_h = max(110, round(thumb_w * h / w))
    pad = 16
    col_gap = 24
    header_h = 54
    pair_header = 38
    row_h = thumb_h + pair_header + pad
    cols = 2 if len(cuts) > 4 else 1
    rows = max(1, math.ceil(max(1, len(cuts)) / cols))
    pair_w = thumb_w * 2 + 12
    board_w = pad * 2 + cols * pair_w + (cols - 1) * col_gap
    board = Image.new("RGB", (board_w, header_h + rows * row_h + pad), "#11141c")
    draw = ImageDraw.Draw(board)
    title_font = _load_font(18)
    small_font = _load_font(12)

    draw.text(
        (pad, 14),
        f"Edit Junction Review  ({len(cuts)} cuts)  |  Left: Outgoing (F-1)  |  Right: Incoming (F)",
        fill="#f2f4f8",
        font=title_font,
    )

    if not cuts:
        draw.text((pad, header_h + 10), "Single-shot timeline (0 internal edit cuts).", fill="#9ea7b8", font=title_font)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        board.save(out_path, quality=92)
        return out_path

    wanted: list[int] = []
    for c in cuts:
        cf = int(c["timeline_in_frames"])
        wanted.extend([max(0, cf - 1), cf])
    imgs = extract_frames(master_path, wanted)

    for idx, c in enumerate(cuts):
        r, col = divmod(idx, cols)
        x = pad + col * (pair_w + col_gap)
        y = header_h + r * row_h
        cf = int(c["timeline_in_frames"])
        prev_c = clips[idx]
        im_out = imgs.get(max(0, cf - 1))
        im_in = imgs.get(cf)
        if im_out:
            board.paste(im_out.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (x, y + pair_header))
        if im_in:
            board.paste(im_in.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (x + thumb_w + 12, y + pair_header))
        draw.rectangle([x + thumb_w + 4, y + pair_header, x + thumb_w + 7, y + pair_header + thumb_h], fill="#f5a623")
        dp = cut_dropouts[idx] if idx < len(cut_dropouts) else {}
        dip_db = dp.get("dip_db", 0.0)
        dip_col = "#ff6b6b" if dp.get("dropout_detected") else "#7ce0c3"
        tr_str = _format_transition(c.get("transition_in"))
        jl_parts = []
        if c.get("j_cut_frames"):
            jl_parts.append(f"J:{c['j_cut_frames']}f")
        if prev_c.get("l_cut_frames"):
            jl_parts.append(f"L:{prev_c['l_cut_frames']}f")
        meta_tag = f"{tr_str} ({' '.join(jl_parts)})" if jl_parts else tr_str
        draw.text(
            (x, y + 2),
            f"Cut {idx+1:02d}  {prev_c.get('id')} -> {c.get('id')}  @ F{cf} ({cf/fps:.2f}s)",
            fill="#eef2f9",
            font=small_font,
        )
        draw.text(
            (x, y + 18),
            f"Edit: {meta_tag}  |  AudioDip: {dip_db:+.1f} dB",
            fill=dip_col,
            font=small_font,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)
    return out_path


def render_audio_timeline(
    out_path: Path,
    edit_ir: dict[str, Any],
    base_dir: Path,
    pcm: np.ndarray,
    ebu: dict[str, Any],
    shot_lufs: list[dict[str, Any]],
    cut_dropouts: list[dict[str, Any]],
    silences: list[dict[str, float]],
    baseline_ebu: dict[str, Any] | None = None,
    stem_rms_db: dict[int, float] | None = None,
) -> Path:
    """Pure-PIL studio acoustic dashboard (no matplotlib required)."""
    W, H = 1600, 960
    img = Image.new("RGB", (W, H), "#0f131b")
    draw = ImageDraw.Draw(img)
    title_font = _load_font(20)
    hdr_font = _load_font(14)
    small_font = _load_font(12)

    fps = int(edit_ir.get("fps", 24))
    total_frames = int(edit_ir["total_frames"])
    duration_s = max(0.001, total_frames / fps)
    target_lufs = float(edit_ir.get("target_lufs", -14.0))
    target_tp = float(edit_ir.get("target_tp_dbtp", -1.0))
    meas_i = ebu.get("integrated_lufs")
    meas_tp = ebu.get("true_peak_dbtp")
    meas_lra = ebu.get("lra_lu")
    n_drop = sum(1 for d in cut_dropouts if d.get("dropout_detected"))

    # Header bar
    draw.rectangle([0, 0, W, 68], fill="#171d2a")
    draw.text(
        (24, 12),
        f"Audio Post & Loudness Dashboard  —  {edit_ir.get('project_name', 'Film')}  ({duration_s:.2f}s / {total_frames}f @ {fps}fps)",
        fill="#f4f6fb",
        font=title_font,
    )
    i_str = f"{meas_i:.2f} LUFS" if meas_i is not None else "N/A"
    tp_str = f"{meas_tp:.2f} dBTP" if meas_tp is not None else "N/A"
    lra_str = f"{meas_lra:.2f} LU" if meas_lra is not None else "N/A"
    base_delta = ""
    if baseline_ebu and baseline_ebu.get("integrated_lufs") is not None:
        base_delta = f"  |  Baseline: {baseline_ebu['integrated_lufs']:.2f} LUFS / TP {baseline_ebu.get('true_peak_dbtp', 0.0):.2f} dBTP"
    status_col = "#6ee7b7" if (meas_i is not None and abs(meas_i - target_lufs) <= 0.5 and (meas_tp or -99) <= target_tp + 0.05 and n_drop == 0) else "#fbbf24"
    draw.text(
        (24, 42),
        f"Profile: {edit_ir.get('audio_profile', 'commercial_web')}  |  Integrated: {i_str} (Target {target_lufs:.1f})  |  True Peak: {tp_str} (Max {target_tp:.1f})  |  LRA: {lra_str}  |  Cut Dropouts: {n_drop}{base_delta}",
        fill=status_col,
        font=hdr_font,
    )

    left_x, right_x = 128, W - 36
    plot_w = right_x - left_x

    def t_to_x(t_s: float) -> int:
        return left_x + int(round(max(0.0, min(1.0, t_s / duration_s)) * plot_w))

    clips = list(edit_ir.get("clips") or [])
    cut_times = [int(c["timeline_in_frames"]) / fps for c in clips[1:]]

    # Panel 1: Waveform + RMS + Cut Markers
    p1_top, p1_bot = 92, 300
    p1_mid = (p1_top + p1_bot) // 2
    draw.rectangle([left_x, p1_top, right_x, p1_bot], fill="#141a26", outline="#2a3449")
    draw.text((left_x + 8, p1_top - 20), "1. Master Waveform & RMS Envelope + Video Cuts / J-L Overlap Brackets", fill="#cdd7ec", font=hdr_font)
    draw.line([(left_x, p1_mid), (right_x, p1_mid)], fill="#2b354b", width=1)
    if pcm.shape[0] > 0:
        mono = np.mean(pcm, axis=1)
        bins = plot_w
        edges = np.linspace(0, mono.shape[0], bins + 1, dtype=int)
        half_h = (p1_bot - p1_top) // 2 - 8
        for col_i in range(bins):
            seg = mono[edges[col_i]:max(edges[col_i] + 1, edges[col_i + 1])]
            if seg.size == 0:
                continue
            pk = min(1.0, float(np.max(np.abs(seg))))
            rms = min(1.0, float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))))
            x = left_x + col_i
            draw.line([(x, p1_mid - int(pk * half_h)), (x, p1_mid + int(pk * half_h))], fill="#2e6f95", width=1)
            draw.line([(x, p1_mid - int(rms * half_h)), (x, p1_mid + int(rms * half_h))], fill="#62d6c4", width=1)
    for c in clips:
        cx = t_to_x(int(c["timeline_in_frames"]) / fps)
        draw.line([(cx, p1_top), (cx, p1_bot)], fill="#f5a623", width=1)
        draw.text((cx + 3, p1_top + 4), str(c.get("id", "")), fill="#ffd180", font=small_font)
        if c.get("j_cut_frames"):
            jx = t_to_x(max(0.0, (int(c["timeline_in_frames"]) - int(c["j_cut_frames"])) / fps))
            draw.line([(jx, p1_bot - 10), (cx, p1_bot - 10)], fill="#f472b6", width=3)
        if c.get("l_cut_frames"):
            ex = t_to_x(min(duration_s, (int(c["timeline_in_frames"]) + int(c["timeline_duration_frames"])) / fps))
            lx = t_to_x(min(duration_s, (int(c["timeline_in_frames"]) + int(c["timeline_duration_frames"]) + int(c["l_cut_frames"])) / fps))
            draw.line([(ex, p1_bot - 16), (lx, p1_bot - 16)], fill="#a78bfa", width=3)

    # Panel 2: EBU R128 Momentary / Short-Term LUFS Curve
    p2_top, p2_bot = 336, 546
    draw.rectangle([left_x, p2_top, right_x, p2_bot], fill="#141a26", outline="#2a3449")
    draw.text((left_x + 8, p2_top - 20), "2. EBU R128 Momentary (cyan) & Short-Term (amber) Loudness Curve (LUFS) + Silence/Vacuum Bands", fill="#cdd7ec", font=hdr_font)

    def lufs_to_y(db: float) -> int:
        clamped = max(-42.0, min(0.0, db))
        frac = (0.0 - clamped) / 42.0
        return max(p2_top + 1, min(p2_bot - 2, p2_top + int(round(frac * (p2_bot - p2_top - 2)))))

    # Shaded target ±1 LU band
    y_hi = lufs_to_y(target_lufs + 1.0)
    y_lo = lufs_to_y(target_lufs - 1.0)
    draw.rectangle([left_x + 1, y_hi, right_x - 1, y_lo], fill="#1b3b34")
    draw.line([(left_x, lufs_to_y(target_lufs)), (right_x, lufs_to_y(target_lufs))], fill="#34d399", width=2)
    for db in (-6, -14, -24, -36):
        gy = lufs_to_y(db)
        draw.line([(left_x, gy), (right_x, gy)], fill="#232c3d", width=1)
        draw.text((16, gy - 7), f"{db:3d} LUFS", fill="#8d99ae", font=small_font)

    for s in silences:
        sx0, sx1 = t_to_x(s["start_s"]), t_to_x(s["end_s"])
        draw.rectangle([sx0, p2_top + 1, max(sx0 + 2, sx1), p2_bot - 1], fill="#1d2b45")

    series = ebu.get("series") or []
    if len(series) >= 2:
        pts_m = [(t_to_x(t), lufs_to_y(m)) for t, m, _ in series if m > -70.0]
        pts_s = [(t_to_x(t), lufs_to_y(sv)) for t, _, sv in series if sv > -70.0]
        if len(pts_m) >= 2:
            draw.line(pts_m, fill="#38bdf8", width=2)
        if len(pts_s) >= 2:
            draw.line(pts_s, fill="#fbbf24", width=2)
    for ct in cut_times:
        cx = t_to_x(ct)
        draw.line([(cx, p2_top), (cx, p2_bot)], fill="#3b4259", width=1)

    # Panel 3: Per-Shot Raw vs Leveled LUFS bars
    p3_top, p3_bot = 582, 772
    draw.rectangle([left_x, p3_top, right_x, p3_bot], fill="#141a26", outline="#2a3449")
    draw.text((left_x + 8, p3_top - 20), "3. Per-Shot Loudness Leveling: Raw Source (amber) vs Post Master Segment (cyan)", fill="#cdd7ec", font=hdr_font)

    def bar_y(db: float) -> int:
        clamped = max(-42.0, min(-4.0, db))
        frac = (-4.0 - clamped) / 38.0
        return max(p3_top + 1, min(p3_bot - 2, p3_top + int(round(frac * (p3_bot - p3_top - 2)))))

    draw.line([(left_x, bar_y(target_lufs)), (right_x, bar_y(target_lufs))], fill="#34d399", width=2)
    for db in (-10, -14, -20, -30, -40):
        gy = bar_y(db)
        draw.line([(left_x, gy), (right_x, gy)], fill="#232c3d", width=1)
        draw.text((16, gy - 7), f"{db:3d} LUFS", fill="#8d99ae", font=small_font)

    n_shots = max(1, len(shot_lufs))
    slot_w = plot_w / n_shots
    bw = max(4, min(26, int(slot_w * 0.34)))
    for i, sl in enumerate(shot_lufs):
        cx = left_x + int((i + 0.5) * slot_w)
        r_lufs = sl.get("raw_lufs")
        p_lufs = sl.get("post_lufs")
        if r_lufs is not None:
            draw.rectangle([cx - bw - 2, bar_y(r_lufs), cx - 2, p3_bot - 1], fill="#d97706")
        if p_lufs is not None:
            draw.rectangle([cx + 2, bar_y(p_lufs), cx + bw + 2, p3_bot - 1], fill="#22d3ee")
        if n_shots <= 24 or i % 2 == 0:
            draw.text((cx - bw, p3_bot + 3), str(sl.get("id", f"S{i+1}")), fill="#a6b2c8", font=small_font)

    # Panel 4: 4-Stem Activity & Subtitles Strip
    p4_top, p4_bot = 808, 938
    draw.rectangle([left_x, p4_top, right_x, p4_bot], fill="#141a26", outline="#2a3449")
    draw.text((left_x + 8, p4_top - 20), "4. 4-Stem Audio Lanes (A1-A4) & Subtitle Timing Strip", fill="#cdd7ec", font=hdr_font)

    lane_rows = [
        (-1, "A1 Dialogue", "#38bdf8"),
        (-2, "A2 SFX", "#fb923c"),
        (-3, "A3 RoomTone", "#a78bfa"),
        (-4, "A4 Music", "#34d399"),
        (0, "Subtitles", "#facc15"),
    ]
    lane_h = (p4_bot - p4_top) // len(lane_rows)
    audio_events = list(edit_ir.get("audio_events") or [])
    subtitles = list(edit_ir.get("subtitles") or [])
    rms_map = stem_rms_db or {}
    for r_i, (lane_key, label, col) in enumerate(lane_rows):
        ry0 = p4_top + r_i * lane_h + 4
        ry1 = p4_top + (r_i + 1) * lane_h - 4
        draw.text((14, ry0 + 2), label, fill="#cbd5e1", font=small_font)
        if lane_key < 0:
            lane_rms = rms_map.get(lane_key)
            is_silent = lane_rms is not None and lane_rms < -80.0
            matched = [e for e in audio_events if int(e.get("lane", -99)) == lane_key]
            if is_silent:
                draw.rectangle([left_x + 1, ry0, right_x - 1, ry1], fill="#1d2433", outline="#323d52")
                draw.text((left_x + 12, ry0 + 2), f"(silent / unused stem, RMS {lane_rms:.0f} dBFS)", fill="#7b8aa6", font=small_font)
            else:
                for ev in matched:
                    x0 = t_to_x(int(ev.get("timeline_in_frames", 0)) / fps)
                    x1 = t_to_x((int(ev.get("timeline_in_frames", 0)) + int(ev.get("duration_frames", 0))) / fps)
                    draw.rectangle([x0, ry0, max(x0 + 2, x1), ry1], fill=col)
                if not matched:
                    draw.rectangle([left_x + 1, ry0, right_x - 1, ry1], fill="#1d2433", outline="#323d52")
                    draw.text((left_x + 12, ry0 + 2), "(no events)", fill="#7b8aa6", font=small_font)
        else:
            for sub in subtitles:
                x0 = t_to_x(float(sub.get("start_s", 0.0)))
                x1 = t_to_x(float(sub.get("end_s", 0.0)))
                draw.rectangle([x0, ry0, max(x0 + 2, x1), ry1], fill=col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _check_subtitles_and_clean_diff(
    edit_ir: dict[str, Any],
    master_path: Path,
    clean_path: Path | None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    fps = int(edit_ir.get("fps", 24))
    w, h = int(edit_ir["width"]), int(edit_ir["height"])
    total_frames = int(edit_ir["total_frames"])
    subtitles = list(edit_ir.get("subtitles") or [])

    # Static subtitle CPS & overlap checks
    prev_end = -1.0
    max_cps = 0.0
    overlaps = 0
    for i, sub in enumerate(subtitles, 1):
        s0 = float(sub.get("start_s", 0.0))
        s1 = float(sub.get("end_s", 0.0))
        txt = str(sub.get("text") or "").strip()
        dur = max(1e-6, s1 - s0)
        if s0 < prev_end - 1e-3:
            overlaps += 1
        prev_end = max(prev_end, s1)
        cps = len(txt.replace("\n", "").replace(" ", "")) / dur
        max_cps = max(max_cps, cps)
        if cps > 24.0:
            errors.append(f"Subtitle #{i} CPS={cps:.1f} > 24 chars/s: {txt!r}")
        elif cps > 18.0:
            warnings.append(f"Subtitle #{i} CPS={cps:.1f} > 18 chars/s: {txt!r}")
    if overlaps:
        errors.append(f"Subtitles contain {overlaps} overlapping cues")

    diff_stats: dict[str, Any] = {
        "cue_count": len(subtitles),
        "max_cps": round(max_cps, 2),
        "overlaps": overlaps,
        "clean_vs_master_checked": False,
        "non_cue_max_mad": None,
        "subtitle_bottom_clearance_pct": None,
    }

    if clean_path and clean_path.is_file() and master_path.is_file():
        diff_stats["clean_vs_master_checked"] = True
        cue_ranges = [(float(s.get("start_s", 0.0)), float(s.get("end_s", 0.0))) for s in subtitles]

        # Find frames strictly outside subtitle cues
        non_cue_frames: list[int] = []
        for f in range(0, total_frames, max(1, total_frames // 20)):
            t = f / fps
            if not any(a - 0.08 <= t <= b + 0.08 for a, b in cue_ranges):
                non_cue_frames.append(f)
                if len(non_cue_frames) >= 4:
                    break

        cue_mid_frames: list[int] = []
        for a, b in cue_ranges[:8]:
            mf = max(0, min(total_frames - 1, int(round(((a + b) * 0.5) * fps))))
            cue_mid_frames.append(mf)

        wanted = sorted(set(non_cue_frames + cue_mid_frames))
        if wanted:
            m_imgs = extract_frames(master_path, wanted)
            c_imgs = extract_frames(clean_path, wanted)

            non_cue_mads = []
            for f in non_cue_frames:
                if f in m_imgs and f in c_imgs:
                    ma = np.asarray(m_imgs[f], dtype=np.float32)
                    ca = np.asarray(c_imgs[f], dtype=np.float32)
                    non_cue_mads.append(float(np.mean(np.abs(ma - ca))))
            if non_cue_mads:
                max_mad = max(non_cue_mads)
                diff_stats["non_cue_max_mad"] = round(max_mad, 3)
                if max_mad > 3.5:
                    errors.append(f"clean_mp4 vs master_mp4 diverged outside subtitle cues (max MAD={max_mad:.2f})")

            y_max_seen = 0
            cue_pixels_detected = 0
            for f in cue_mid_frames:
                if f in m_imgs and f in c_imgs:
                    ma = np.asarray(m_imgs[f], dtype=np.int16)
                    ca = np.asarray(c_imgs[f], dtype=np.int16)
                    mask = np.max(np.abs(ma - ca), axis=2) > 22
                    ys = np.where(mask)[0]
                    if ys.size >= 20:
                        cue_pixels_detected += 1
                        y_max_seen = max(y_max_seen, int(np.max(ys)))
            if cue_pixels_detected > 0:
                clearance_pct = round((1.0 - (y_max_seen / float(h))) * 100.0, 2)
                diff_stats["subtitle_bottom_clearance_pct"] = clearance_pct
                diff_stats["subtitle_y_max_px"] = y_max_seen
                if h > w:
                    # 9:16 Douyin/TikTok/Reels bottom bar clearance check
                    if clearance_pct < 18.0:
                        errors.append(
                            f"9:16 subtitle bottom clearance {clearance_pct:.1f}% < 18% (collides with platform bottom UI bar)"
                        )
                    elif clearance_pct < 21.0:
                        warnings.append(
                            f"9:16 subtitle bottom clearance {clearance_pct:.1f}% < 21% recommended Douyin/Reels safe margin"
                        )
    return diff_stats, errors, warnings


def _run_optional_asr(master_path: Path, edit_ir: dict[str, Any], out_dir: Path) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    sensevoice_dir = Path(str(CFG.get("sensevoice_dir") or ""))
    if not (sensevoice_dir / "model.int8.onnx").is_file():
        warnings.append("Blind ASR requested (--asr) but SenseVoice model not found locally; skipped.")
        return {"skipped": True, "reason": "sensevoice_missing"}, warnings
    try:
        import qa_media  # local repo module
        asr_dir = out_dir / "asr"
        qa_media.blind_asr((master_path,), evidence_dir=asr_dir, first_number=1, use_whisper=False)
        sv_path = asr_dir / "pass1-sensevoice-blind.json"
        sv = json.loads(sv_path.read_text(encoding="utf-8"))
        transcript = str(sv.get("raw_transcript") or "")
        expected = "".join(str(s.get("text") or "") for s in (edit_ir.get("subtitles") or []))
        norm_t = re.sub(r"[^\w\u4e00-\u9fff]+", "", transcript.lower())
        norm_e = re.sub(r"[^\w\u4e00-\u9fff]+", "", expected.lower())
        match_ratio = None
        if norm_e:
            # Simple character-level overlap ratio
            from difflib import SequenceMatcher
            match_ratio = round(SequenceMatcher(None, norm_e, norm_t).ratio(), 4)
        return {
            "skipped": False,
            "raw_transcript": transcript,
            "expected_text": expected,
            "match_ratio": match_ratio,
            "evidence_json": str(sv_path),
        }, warnings
    except Exception as exc:
        warnings.append(f"Blind ASR failed gracefully: {exc}")
        return {"skipped": True, "error": str(exc)}, warnings


def run_delivery_qa(
    edit_ir_path: Path,
    out_dir: Path,
    *,
    baseline_path: Path | None = None,
    nle_dir: Path | None = None,
    run_asr: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    edit_ir_path = edit_ir_path.resolve(strict=True)
    edit_ir = json.loads(edit_ir_path.read_text(encoding="utf-8-sig"))
    base_dir = edit_ir_path.parent
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fps = int(edit_ir.get("fps", 24))
    width = int(edit_ir["width"])
    height = int(edit_ir["height"])
    total_frames = int(edit_ir["total_frames"])
    target_lufs = float(edit_ir.get("target_lufs", -14.0))
    target_tp = float(edit_ir.get("target_tp_dbtp", -1.0))

    outputs = edit_ir.get("outputs") or {}
    master_mp4 = _resolve_ir_path(outputs.get("master_mp4"), base_dir)
    clean_mp4 = _resolve_ir_path(outputs.get("clean_mp4"), base_dir)
    if master_mp4 is None or not master_mp4.is_file():
        raise FileNotFoundError(f"Master MP4 not found: {outputs.get('master_mp4')}")

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Container, codec, BT.709 color tags, and full decode
    info = probe_media(master_mp4, count_frames=True)
    v, a = _get_streams(info)
    if v is None:
        errors.append("master_mp4 has no video stream")
    if a is None:
        errors.append("master_mp4 has no audio stream")

    container_report: dict[str, Any] = {"master_mp4": str(master_mp4)}
    if v is not None:
        vw, vh = int(v.get("width", 0)), int(v.get("height", 0))
        nb_frames = int(v.get("nb_read_frames") or v.get("nb_frames") or 0)
        avg_fps = v.get("avg_frame_rate", "0/1")
        sar = v.get("sample_aspect_ratio", "1:1")
        cs = v.get("color_space", "unknown")
        cp = v.get("color_primaries", "unknown")
        ct = v.get("color_transfer", "unknown")
        cr = v.get("color_range", "unknown")
        container_report.update({
            "width": vw,
            "height": vh,
            "sar": sar,
            "nb_read_frames": nb_frames,
            "avg_frame_rate": avg_fps,
            "color_space": cs,
            "color_primaries": cp,
            "color_transfer": ct,
            "color_range": cr,
            "video_duration_s": float(v.get("duration") or (info.get("format") or {}).get("duration") or 0.0),
        })
        if (vw, vh) != (width, height):
            errors.append(f"Dimension mismatch: {vw}x{vh} != expected {width}x{height}")
        if sar not in ("1:1", "N/A", "0:1", ""):
            errors.append(f"Non-square SAR: {sar}")
        if Fraction(avg_fps) != Fraction(fps, 1):
            errors.append(f"CFR frame rate mismatch: {avg_fps} != {fps}/1")
        if nb_frames != total_frames:
            errors.append(f"Frame count mismatch: {nb_frames} != {total_frames}")
        if (cs, cp, ct, cr) != ("bt709", "bt709", "bt709", "tv"):
            errors.append(
                f"BT.709 color-tag violation: space={cs}, primaries={cp}, transfer={ct}, range={cr} "
                "(expected bt709/bt709/bt709/tv)"
            )

    if a is not None and v is not None:
        a_dur = float(a.get("duration") or 0.0)
        v_dur = float(container_report.get("video_duration_s", 0.0))
        a_start = float(a.get("start_time") or 0.0)
        v_start = float(v.get("start_time") or 0.0)
        container_report.update({
            "audio_sample_rate": int(a.get("sample_rate") or 0),
            "audio_channels": int(a.get("channels") or 0),
            "audio_duration_s": a_dur,
            "av_start_delta_s": round(abs(v_start - a_start), 5),
            "av_duration_delta_s": round(abs(v_dur - a_dur), 5),
        })
        if abs(v_start - a_start) > 0.005:
            errors.append(f"A/V start time drift: {abs(v_start - a_start):.4f}s > 0.005s")
        if abs(v_dur - a_dur) > (1.0 / fps + 0.02):
            errors.append(f"A/V duration drift: {abs(v_dur - a_dur):.4f}s")

    # Full-frame decode check
    dec = _run([
        FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-xerror",
        "-i", master_mp4, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", NULL_SINK,
    ], check=False)
    container_report["full_decode_ok"] = dec.returncode == 0
    if dec.returncode != 0:
        errors.append(f"master_mp4 failed full decode: {dec.stderr.decode('utf-8', 'replace')[-400:]}")

    if clean_mp4 and clean_mp4.is_file():
        c_info = probe_media(clean_mp4, count_frames=True)
        cv, _ = _get_streams(c_info)
        if cv:
            c_tags = (cv.get("color_space"), cv.get("color_primaries"), cv.get("color_transfer"), cv.get("color_range"))
            if c_tags != ("bt709", "bt709", "bt709", "tv"):
                errors.append(f"clean_mp4 BT.709 color-tag violation: {c_tags}")
            if int(cv.get("nb_read_frames") or 0) != total_frames:
                errors.append(f"clean_mp4 frame count mismatch: {cv.get('nb_read_frames')} != {total_frames}")

    # 2. Audio loudness, dynamics, clipping, and cut-dropout check
    ebu = measure_ebur128(master_mp4)
    pcm = decode_pcm_stereo_48k(master_mp4)
    clipped_samples = int(np.sum(np.abs(pcm) >= 0.9999)) if pcm.size else 0
    phase_corr = 1.0
    if pcm.shape[0] > 64 and float(np.std(pcm[:, 0])) > 1e-6 and float(np.std(pcm[:, 1])) > 1e-6:
        phase_corr = round(float(np.corrcoef(pcm[:, 0], pcm[:, 1])[0, 1]), 4)

    clips = list(edit_ir.get("clips") or [])
    cut_times = [int(c["timeline_in_frames"]) / fps for c in clips[1:] if int(c["timeline_in_frames"]) > 0]
    audio_vacuums = [(float(v[0]), float(v[1])) for v in (edit_ir.get("audio_vacuums") or [])]
    cut_dropouts = scan_cut_dropouts(pcm, cut_times, sr=48000, audio_vacuums=audio_vacuums)
    defects = detect_silence_and_visual_defects(master_mp4)

    meas_i = ebu["integrated_lufs"]
    meas_tp = ebu["true_peak_dbtp"]
    meas_lra = ebu["lra_lu"]
    if meas_i is None:
        errors.append("Failed to measure integrated LUFS via ebur128")
    else:
        delta_i = abs(meas_i - target_lufs)
        if delta_i > 0.8:
            errors.append(f"Integrated loudness {meas_i:.2f} LUFS deviates > 0.8 LU from target {target_lufs:.1f} LUFS")
        elif delta_i > 0.5:
            warnings.append(f"Integrated loudness {meas_i:.2f} LUFS deviates {delta_i:.2f} LU from target {target_lufs:.1f} LUFS")
    if meas_tp is not None and meas_tp > target_tp + 0.05:
        errors.append(f"True Peak {meas_tp:.2f} dBTP exceeds limit {target_tp:.1f} dBTP")
    if clipped_samples > 0:
        errors.append(f"Digital clipping detected: {clipped_samples} full-scale samples")
    if phase_corr < 0.0:
        warnings.append(f"Negative stereo phase correlation ({phase_corr:.3f})")
    severe_dropouts = [d for d in cut_dropouts if d["dropout_detected"] and d["dip_db"] > 22.0]
    mild_dropouts = [d for d in cut_dropouts if d["dropout_detected"] and d["dip_db"] <= 22.0]
    if severe_dropouts:
        errors.append(f"Severe cut-boundary audio dropouts detected at {len(severe_dropouts)} cut(s)")
    elif mild_dropouts:
        warnings.append(f"Cut-boundary audio dip (>14 dB) detected at {len(mild_dropouts)} cut(s)")

    # Per-shot raw vs post LUFS
    shot_lufs: list[dict[str, Any]] = []
    for idx, c in enumerate(clips):
        t0 = int(c["timeline_in_frames"]) / fps
        t1 = (int(c["timeline_in_frames"]) + int(c["timeline_duration_frames"])) / fps
        s0, s1 = int(round(t0 * 48000)), int(round(t1 * 48000))
        post_lufs = bs1770_integrated_lufs(pcm[s0:s1], 48000) if s1 > s0 else None
        raw_lufs = c.get("raw_lufs")
        if raw_lufs is None:
            src_p = _resolve_ir_path(c.get("source_path"), base_dir)
            if src_p and src_p.is_file():
                src_pcm = decode_pcm_stereo_48k(src_p)
                if src_pcm.shape[0] > 0:
                    ri0 = int(round((int(c.get("src_in_frames", 0)) / fps) * 48000))
                    ri1 = int(round((int(c.get("src_out_frames", c.get("timeline_duration_frames", 24))) / fps) * 48000))
                    seg = src_pcm[ri0:min(src_pcm.shape[0], max(ri0 + 4800, ri1))]
                    raw_lufs = bs1770_integrated_lufs(seg, 48000)
        shot_lufs.append({
            "id": c.get("id", f"S{idx + 1:02d}"),
            "raw_lufs": raw_lufs,
            "post_lufs": post_lufs,
        })

    # 3. Visual defects & per-shot color telemetry (prefer clean_mp4 to exclude subtitle pixels)
    color_source = clean_mp4 if (clean_mp4 and clean_mp4.is_file()) else master_mp4
    sample_map: dict[int, list[int]] = {}
    all_sample_frames: list[int] = []
    for idx, c in enumerate(clips):
        f0 = int(c["timeline_in_frames"])
        dur = int(c["timeline_duration_frames"])
        pts = sorted({
            max(0, min(total_frames - 1, f0 + int(dur * frac)))
            for frac in (0.2, 0.5, 0.8)
        })
        sample_map[idx] = pts
        all_sample_frames.extend(pts)

    sampled_imgs = extract_frames(color_source, all_sample_frames)
    shot_metrics: list[dict[str, Any]] = []
    for idx, c in enumerate(clips):
        pts = sample_map[idx]
        tels = [_frame_telemetry(sampled_imgs[f]) for f in pts if f in sampled_imgs]
        if tels:
            agg = {
                k: round(float(np.median([t[k] for t in tels])), 4)
                for k in ("p05", "medY", "p95", "rb_ratio", "gb_ratio", "hf_energy")
            }
        else:
            agg = {"p05": 0.0, "medY": 0.0, "p95": 0.0, "rb_ratio": 1.0, "gb_ratio": 1.0, "hf_energy": 0.0}
        shot_metrics.append({
            "id": c.get("id", f"S{idx + 1:02d}"),
            "scene_id": c.get("scene_id", "SC01"),
            **({"origin": c["origin"]} if c.get("origin") else {}),
            "is_slate": _is_slate_clip(c),
            **agg,
        })

    # Compute cross-shot color consistency on content shots (excluding SLATE / TITLE_CARD / END_CARD)
    content_metrics = [m for m in shot_metrics if not m.get("is_slate")]
    metric_pool = content_metrics if content_metrics else shot_metrics
    med_ys = [m["medY"] for m in metric_pool]
    p05s = [m["p05"] for m in metric_pool]
    rbs = [m["rb_ratio"] for m in metric_pool]
    color_summary = {
        "content_shot_count": len(content_metrics),
        "slate_shots_excluded": len(shot_metrics) - len(content_metrics),
        "medY_min": round(min(med_ys), 4) if med_ys else 0.0,
        "medY_max": round(max(med_ys), 4) if med_ys else 0.0,
        "medY_range": round(max(med_ys) - min(med_ys), 4) if med_ys else 0.0,
        "medY_std": round(float(np.std(med_ys)), 4) if med_ys else 0.0,
        "p05_min": round(min(p05s), 4) if p05s else 0.0,
        "p05_max": round(max(p05s), 4) if p05s else 0.0,
        "p05_range": round(max(p05s) - min(p05s), 4) if p05s else 0.0,
        "rb_range": round(max(rbs) - min(rbs), 4) if rbs else 0.0,
        "rb_std": round(float(np.std(rbs)), 4) if rbs else 0.0,
    }

    # Filter out black/freeze events strictly inside intentional SLATE (TITLE_CARD / END_CARD) spans
    slate_spans = [
        (int(c["timeline_in_frames"]) / fps - 0.15, (int(c["timeline_in_frames"]) + int(c["timeline_duration_frames"])) / fps + 0.15)
        for c in clips
        if _is_slate_clip(c)
    ]

    def _in_slate(ev: dict[str, float]) -> bool:
        return any(ev["start_s"] >= s0 and ev["end_s"] <= s1 for s0, s1 in slate_spans)

    unexpected_blacks = [ev for ev in defects["black_events"] if not _in_slate(ev)]
    unexpected_freezes = [ev for ev in defects["freeze_events"] if not _in_slate(ev)]
    if unexpected_blacks:
        warnings.append(f"Detected {len(unexpected_blacks)} black-frame segment(s) outside slates (verify if intentional dip)")
    if unexpected_freezes:
        warnings.append(f"Detected {len(unexpected_freezes)} freeze-frame segment(s) outside slates (>0.45s)")

    # Measure stem RMS for Panel 4 silent-stem dimming
    stem_rms_db: dict[int, float] = {}
    stems_map = outputs.get("stems") or {}
    for lane_k, s_key in ((-1, "A1_dialogue"), (-2, "A2_sfx"), (-3, "A3_roomtone"), (-4, "A4_music")):
        sp = _resolve_ir_path(stems_map.get(s_key), base_dir)
        if sp and sp.is_file():
            stem_rms_db[lane_k] = _pcm_rms_db(decode_pcm_stereo_48k(sp))

    # Optional Baseline Before-vs-After comparison
    baseline_report: dict[str, Any] | None = None
    baseline_ebu: dict[str, Any] | None = None
    baseline_aligned = False
    if baseline_path and baseline_path.is_file():
        b_info = probe_media(baseline_path, count_frames=False)
        bv, _ = _get_streams(b_info)
        b_dur = float((bv or {}).get("duration") or (b_info.get("format") or {}).get("duration") or 0.0)
        ir_dur = total_frames / fps
        baseline_aligned = abs(b_dur - ir_dur) <= 0.5
        baseline_ebu = measure_ebur128(baseline_path)
        b_pcm = decode_pcm_stereo_48k(baseline_path)
        b_cut_times = cut_times if baseline_aligned else []
        b_dropouts = scan_cut_dropouts(b_pcm, b_cut_times, sr=48000, audio_vacuums=audio_vacuums)
        content_sample_indices = [i for i, c in enumerate(clips) if not _is_slate_clip(c)] or list(range(len(clips)))
        b_med_ys, b_p05s, b_rbs = [], [], []
        if baseline_aligned:
            b_sample_frames = [f for i in content_sample_indices for f in sample_map[i]]
            b_imgs = extract_frames(baseline_path, b_sample_frames)
            for idx in content_sample_indices:
                tels = [_frame_telemetry(b_imgs[f]) for f in sample_map[idx] if f in b_imgs]
                if tels:
                    b_med_ys.append(float(np.median([t["medY"] for t in tels])))
                    b_p05s.append(float(np.median([t["p05"] for t in tels])))
                    b_rbs.append(float(np.median([t["rb_ratio"] for t in tels])))
        else:
            # Duration mismatch (e.g., full episode baseline vs curated slice): measure raw source mid-frames for exact shot parity
            for idx in content_sample_indices:
                c = clips[idx]
                src_p = _resolve_ir_path(c.get("source_path"), base_dir)
                if src_p and src_p.is_file():
                    s_in = int(c.get("src_in_frames", 0))
                    s_out = int(c.get("src_out_frames", s_in + int(c.get("timeline_duration_frames", 24))))
                    im = extract_frame_at_time(src_p, (s_in + max(1, s_out - s_in) // 2) / fps)
                    if im is not None:
                        t = _frame_telemetry(im)
                        b_med_ys.append(t["medY"])
                        b_p05s.append(t["p05"])
                        b_rbs.append(t["rb_ratio"])
        baseline_report = {
            "path": str(baseline_path),
            "duration_s": round(b_dur, 3),
            "duration_aligned": baseline_aligned,
            "color_source": "baseline_aligned" if baseline_aligned else "matched_raw_sources",
            "color_tags": (
                f"{bv.get('color_space')}/{bv.get('color_primaries')}/{bv.get('color_transfer')}/{bv.get('color_range')}"
                if bv else "unknown"
            ),
            "integrated_lufs": baseline_ebu["integrated_lufs"],
            "true_peak_dbtp": baseline_ebu["true_peak_dbtp"],
            "lra_lu": baseline_ebu["lra_lu"],
            "cut_dropouts": sum(1 for d in b_dropouts if d["dropout_detected"]) if baseline_aligned else None,
            "medY_range": round(max(b_med_ys) - min(b_med_ys), 4) if b_med_ys else None,
            "medY_std": round(float(np.std(b_med_ys)), 4) if b_med_ys else None,
            "p05_range": round(max(b_p05s) - min(b_p05s), 4) if b_p05s else None,
            "rb_range": round(max(b_rbs) - min(b_rbs), 4) if b_rbs else None,
        }

    # 4. Subtitle clean-vs-burn diff & safe zone
    sub_report, sub_errs, sub_warns = _check_subtitles_and_clean_diff(edit_ir, master_mp4, clean_mp4)
    errors.extend(sub_errs)
    warnings.extend(sub_warns)

    # 5. Optional Blind ASR
    asr_report: dict[str, Any] | None = None
    if run_asr:
        asr_report, asr_warns = _run_optional_asr(master_mp4, edit_ir, out_dir)
        warnings.extend(asr_warns)

    # 6. Optional NLE round-trip validation
    nle_report: dict[str, Any] | None = None
    if nle_dir and nle_dir.is_dir():
        nle_report = nle_export.validate_nle_exports(nle_dir, edit_ir)
        errors.extend(nle_report.get("errors") or [])
        warnings.extend(nle_report.get("warnings") or [])

    # 7. Render all 4 visual & audio proof sheets
    proof_paths: dict[str, str] = {}
    proof_paths["before_after_100pct"] = str(
        render_before_after_100pct(
            out_dir / "qa_before_after_100pct.png",
            edit_ir,
            base_dir,
            color_source,
            baseline_path,
            shot_metrics,
            baseline_aligned=baseline_aligned,
        )
    )
    proof_paths["color_match_sheet"] = str(
        render_color_match_sheet(
            out_dir / "qa_color_match_sheet.jpg",
            edit_ir,
            color_source,
            shot_metrics,
        )
    )
    proof_paths["junctions"] = str(
        render_junctions_sheet(
            out_dir / "qa_junctions.jpg",
            edit_ir,
            master_mp4,
            cut_dropouts,
        )
    )
    proof_paths["audio_timeline"] = str(
        render_audio_timeline(
            out_dir / "qa_audio_timeline.png",
            edit_ir,
            base_dir,
            pcm,
            ebu,
            shot_lufs,
            cut_dropouts,
            defects["silence_events"],
            baseline_ebu=baseline_ebu,
            stem_rms_db=stem_rms_db,
        )
    )

    ok = (not errors) and (not strict or not warnings)
    report: dict[str, Any] = {
        "schema_version": "flow_delivery_qa.v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "ok": ok,
        "strict": strict,
        "project_name": edit_ir.get("project_name", master_mp4.stem),
        "errors": errors,
        "warnings": warnings,
        "container": container_report,
        "audio": {
            "profile": edit_ir.get("audio_profile", "commercial_web"),
            "target_lufs": target_lufs,
            "target_tp_dbtp": target_tp,
            "integrated_lufs": meas_i,
            "true_peak_dbtp": meas_tp,
            "lra_lu": meas_lra,
            "clipped_samples": clipped_samples,
            "phase_correlation": phase_corr,
            "cut_dropout_count": sum(1 for d in cut_dropouts if d["dropout_detected"]),
            "cut_dropouts": cut_dropouts,
            "shot_lufs": shot_lufs,
            "silence_events": defects["silence_events"],
        },
        "visual": {
            "color_summary": color_summary,
            "shot_metrics": shot_metrics,
            "black_events": unexpected_blacks,
            "freeze_events": unexpected_freezes,
            "slate_expected_events": {
                "black_events": [ev for ev in defects["black_events"] if _in_slate(ev)],
                "freeze_events": [ev for ev in defects["freeze_events"] if _in_slate(ev)],
            },
        },
        "subtitles": sub_report,
        "baseline_comparison": baseline_report,
        "asr": asr_report,
        "nle_validation": nle_report,
        "proof_sheets": proof_paths,
    }

    (out_dir / "qc_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "qc_report.md").write_text(_format_markdown_report(report), encoding="utf-8")
    return report


def _format_markdown_report(report: dict[str, Any]) -> str:
    c = report["container"]
    a = report["audio"]
    v = report["visual"]["color_summary"]
    s = report["subtitles"]
    b = report.get("baseline_comparison")

    lines = [
        f"# Commercial Delivery QC Report — {report['project_name']}",
        "",
        f"- **Overall Verdict**: `{'PASS' if report['ok'] else 'FAIL'}` (`{len(report['errors'])}` errors, `{len(report['warnings'])}` warnings)",
        f"- **Master File**: `{c.get('master_mp4')}`",
        f"- **Spec**: `{c.get('width')}x{c.get('height')}` · `{c.get('nb_read_frames')}f` @ `{c.get('avg_frame_rate')}` · Color `{c.get('color_space')}/{c.get('color_primaries')}/{c.get('color_transfer')}/{c.get('color_range')}` · Full Decode: `{c.get('full_decode_ok')}`",
        "",
        "## Key Metrics Summary",
        "| Metric | Pro-Post Measured | Target / Rule |" + (" Baseline |" if b else ""),
        "| :--- | :--- | :--- |" + (" :--- |" if b else ""),
        f"| Color Tags | `{c.get('color_space')}/{c.get('color_primaries')}/{c.get('color_transfer')}/{c.get('color_range')}` | `bt709/bt709/bt709/tv` |" + (f" `{b['color_tags']}` |" if b else ""),
        f"| Integrated Loudness | `{a['integrated_lufs']} LUFS` | `{a['target_lufs']} ± 0.5 LUFS` |" + (f" `{b['integrated_lufs']} LUFS` |" if b else ""),
        f"| True Peak | `{a['true_peak_dbtp']} dBTP` | `<= {a['target_tp_dbtp']} dBTP` |" + (f" `{b['true_peak_dbtp']} dBTP` |" if b else ""),
        f"| Loudness Range (LRA) | `{a['lra_lu']} LU` | `<= 10 LU (web)` |" + (f" `{b['lra_lu']} LU` |" if b else ""),
        f"| Cut-Boundary Dropouts | `{a['cut_dropout_count']}` | `0` |" + (f" `{b['cut_dropouts']}` |" if b else ""),
        f"| Cross-Shot `medY` Range | `{v['medY_range']}` (std `{v['medY_std']}`) | Tight per scene |" + (f" `{b['medY_range']}` (std `{b['medY_std']}`) |" if b else ""),
        f"| Cross-Shot `p05` Range | `{v['p05_range']}` | Grounded blacks |" + (f" `{b['p05_range']}` |" if b else ""),
        f"| Cross-Shot `R/B` Range | `{v['rb_range']}` | Consistent WB |" + (f" `{b['rb_range']}` |" if b else ""),
        f"| Subtitle Bottom Clearance | `{s.get('subtitle_bottom_clearance_pct')}%` | `>= 21% (9:16)` |" + (" — |" if b else ""),
        "",
        "## Proof Sheets for Mandatory Human Review",
        *[f"- **{k}**: `{p}`" for k, p in report["proof_sheets"].items()],
        "",
    ]
    if report["errors"]:
        lines += ["## Errors", *[f"- [ERROR] {e}" for e in report["errors"]], ""]
    if report["warnings"]:
        lines += ["## Warnings", *[f"- [WARN] {w}" for w in report["warnings"]], ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edit-ir", required=True, type=Path, help="Path to canonical *.edit_ir.json")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for QC reports and proof sheets")
    parser.add_argument("--baseline", type=Path, help="Optional baseline MP4 for before/after comparison")
    parser.add_argument("--nle-dir", type=Path, help="Optional NLE export directory to validate")
    parser.add_argument("--asr", action="store_true", help="Run optional offline blind ASR check (SenseVoice)")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failures (non-zero exit)")
    args = parser.parse_args(argv)

    report = run_delivery_qa(
        args.edit_ir,
        args.out_dir,
        baseline_path=args.baseline,
        nle_dir=args.nle_dir,
        run_asr=args.asr,
        strict=args.strict,
    )
    print(f"QC {'PASS' if report['ok'] else 'FAIL'}  errors={len(report['errors'])}  warnings={len(report['warnings'])}")
    print(f"Report: {args.out_dir.resolve() / 'qc_report.md'}")
    for err in report["errors"]:
        print(f"ERROR: {err}", file=sys.stderr)
    for warn in report["warnings"]:
        print(f"WARN:  {warn}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
