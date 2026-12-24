"""Shared V2 configuration normalization, CPU-only PyAV/FFmpeg media I/O, and evidence helpers.

All V2 modules run strictly on CPU (CUDA disabled, offline local models only) and keep
24 fps, 48 kHz stereo (2000 samples/frame), and canonical BT.709 TV invariants.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Iterator

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_binary, resolve_repo_path

# Enforce strict CPU-only, offline execution whenever V2 modules load.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

FPS = 24
SAMPLE_RATE = 48000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS  # Exact 2000 samples/frame at 24 fps
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Canonical default V2 feature configuration
DEFAULT_V2_CONFIG: dict[str, Any] = {
    "match": True,
    "faces": True,
    "temporal": True,
    "captions": "align",
    "rhythm": "suggest",
    "audio": True,
    "masks": True,
    "graphics": True,
    "cover": True,
    "variants": [],
    "review": {
        "enabled": True,
        "max_highlight_clip_increase": 0.03,
        "max_black_crush_increase": 0.04,
        "min_hf_energy_ratio": 0.72,
        "max_hf_energy_ratio": 1.48,
        "min_face_sface_cosine": 0.85,
        "min_frame_ssim": 0.72,
        "max_flicker_increase_ratio": 1.35,
    },
}

# AVColor enums (FFmpeg/PyAV numeric constants)
_CS_TO_NAME = {
    0: "gbr",
    1: "bt709",
    2: "unknown",
    4: "fcc",
    5: "bt470bg",
    6: "smpte170m",
    7: "smpte240m",
    9: "bt2020nc",
    10: "bt2020c",
}
_CP_TO_NAME = {
    1: "bt709",
    2: "unknown",
    4: "bt470m",
    5: "bt470bg",
    6: "smpte170m",
    7: "smpte240m",
    9: "bt2020",
}
_TRC_TO_NAME = {
    1: "bt709",
    2: "unknown",
    4: "bt470m",
    5: "bt470bg",
    6: "smpte170m",
    7: "smpte240m",
    8: "linear",
    13: "iec61966-2-1",
    16: "smpte2084",
    18: "arib-std-b67",
}
_RANGE_TO_NAME = {
    0: "unknown",
    1: "tv",
    2: "pc",
}


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_executable_accessible(path: Path | str | None) -> bool:
    if not path:
        return False
    p = Path(path)
    try:
        if p.is_file():
            return os.access(str(p), os.R_OK)
    except OSError:
        return False
    found = shutil.which(str(path))
    if not found:
        return False
    try:
        return Path(found).is_file() and os.access(found, os.R_OK)
    except OSError:
        return False


def get_ffmpeg_bins() -> tuple[Path | None, Path | None]:
    cfg = load_config()
    ff = resolve_binary(cfg.get("ffmpeg", "ffmpeg"), "ffmpeg")
    fp = resolve_binary(cfg.get("ffprobe", "ffprobe"), "ffprobe")
    return (ff if is_executable_accessible(ff) else None, fp if is_executable_accessible(fp) else None)


def resolve_local_tool_paths() -> dict[str, Path]:
    """Resolve local offline model & tool paths via config_loader (zero hardcoded user paths)."""
    cfg = load_config()
    drama_root = Path(cfg.get("drama_studio_root") or "C:/AI/drama-studio")
    ai_root = drama_root.parent if drama_root.parent.exists() else Path("C:/AI")
    opencv_deps = Path(cfg.get("opencv_deps") or (ai_root / "Continuity-QA" / "deps"))
    continuity_models = opencv_deps.parent / "models"
    sensevoice_dir = Path(cfg.get("sensevoice_dir") or (ai_root / "VoiceQA-CPU" / "second-asr"))
    whisper_script = Path(cfg.get("whisper_script") or (ai_root / "ASR-CPU" / "blind-transcribe.py"))
    asr_cpu_dir = whisper_script.parent
    voiceqa_root = sensevoice_dir.parent
    openvoice_dir = voiceqa_root / "openvoice"
    vibe_dir = Path(cfg.get("vibe_video_pipeline_root") or (ai_root / "vibe-video-pipeline"))
    return {
        "ai_root": ai_root,
        "drama_studio_root": drama_root,
        "opencv_deps": opencv_deps,
        "continuity_models": continuity_models,
        "yunet_model": continuity_models / "face_detection_yunet_2023mar.onnx",
        "sface_model": continuity_models / "face_recognition_sface_2021dec.onnx",
        "sensevoice_dir": sensevoice_dir,
        "asr_cpu_dir": asr_cpu_dir,
        "whisper_small_dir": asr_cpu_dir / "models" / "faster-whisper-small",
        "whisper_turbo_dir": asr_cpu_dir / "models" / "faster-whisper-large-v3-turbo",
        "hdemucs_weights": openvoice_dir / "hdemucs_high_trained.pt",
        "vibe_analyze_music": vibe_dir / "scripts" / "analyze_music.py",
    }


def load_opencv(deps_override: Path | None = None):
    """Load CPU-only OpenCV from local Continuity-QA deps."""
    tools = resolve_local_tool_paths()
    deps = Path(deps_override) if deps_override else tools["opencv_deps"]
    try:
        if (deps / "cv2").is_dir() and str(deps) not in sys.path:
            sys.path.insert(0, str(deps))
    except OSError:
        pass
    import cv2  # type: ignore

    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    try:
        cv2.setNumThreads(2)
    except Exception:
        pass
    return cv2


def load_font(size_px: int, style: str = "sans") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cfg = load_config()
    if style == "serif":
        candidates = [
            Path(r"C:\Windows\Fonts\NotoSerifSC-VF.ttf"),
            Path(r"C:\Windows\Fonts\STZHONGS.TTF"),
            Path(r"C:\Windows\Fonts\STSONG.TTF"),
            Path(str(cfg.get("font") or "")),
            Path(r"C:\Windows\Fonts\msyh.ttc"),
        ]
    else:
        candidates = [
            Path(r"C:\Windows\Fonts\msyhbd.ttc"),
            Path(str(cfg.get("font") or "")),
            Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
            Path(r"C:\Windows\Fonts\msyh.ttc"),
            Path(r"C:\Windows\Fonts\segoeui.ttf"),
            Path(r"C:\Windows\Fonts\arial.ttf"),
        ]
    for cand in candidates:
        try:
            if cand and str(cand) and cand.is_file():
                return ImageFont.truetype(str(cand), size_px)
        except OSError:
            continue
    return ImageFont.load_default()


def feature_enabled(cfg: dict[str, Any], key: str) -> bool:
    val = cfg.get(key)
    if val is None or val is False:
        return False
    if isinstance(val, str):
        return val.strip().lower() not in ("", "off", "false", "none", "disabled")
    if isinstance(val, dict):
        return bool(val.get("enabled", True))
    return bool(val)


def feature_dict(cfg: dict[str, Any], key: str, default_mode: str | None = None) -> dict[str, Any]:
    val = cfg.get(key)
    if val is None or val is False:
        return {"enabled": False}
    if val is True:
        out: dict[str, Any] = {"enabled": True}
        if default_mode is not None:
            out["mode"] = default_mode
        return out
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("", "off", "false", "none", "disabled"):
            return {"enabled": False, "mode": "off"}
        return {"enabled": True, "mode": low}
    if isinstance(val, dict):
        out = deepcopy(val)
        out.setdefault("enabled", True)
        if default_mode is not None:
            out.setdefault("mode", default_mode)
        return out
    raise ValueError(f"Invalid v2.{key} configuration: {val!r}")


def normalize_v2_config(raw_v2: Any, *, cli_enabled: bool = False) -> dict[str, Any] | None:
    """Normalize top-level `"v2"` JSON config and `--v2` CLI flag.

    Returns ``None`` when V2 is not requested (preserving legacy behavior 100%).
    """
    if raw_v2 is False and not cli_enabled:
        return None
    if raw_v2 is None and not cli_enabled:
        return None

    cfg = deepcopy(DEFAULT_V2_CONFIG)
    if isinstance(raw_v2, dict):
        if raw_v2.get("enabled") is False and not cli_enabled:
            return None
        for k, v in raw_v2.items():
            if k == "review" and isinstance(v, dict):
                cfg["review"] = {**cfg["review"], **v}
            elif k != "enabled":
                cfg[k] = deepcopy(v)
    elif raw_v2 not in (None, True):
        raise ValueError(f"Top-level 'v2' must be a boolean or object, got {type(raw_v2).__name__}")

    # Validate feature values early
    cap_mode = feature_dict(cfg, "captions", default_mode="align").get("mode", "align")
    if cap_mode not in ("off", "align", "generate", "verify"):
        raise ValueError(f"Unsupported v2.captions mode {cap_mode!r}; expected off|align|generate|verify")

    rhy_mode = feature_dict(cfg, "rhythm", default_mode="suggest").get("mode", "suggest")
    if rhy_mode not in ("off", "suggest", "apply"):
        raise ValueError(f"Unsupported v2.rhythm mode {rhy_mode!r}; expected off|suggest|apply")

    variants = cfg.get("variants")
    if variants is None:
        cfg["variants"] = []
    else:
        if not isinstance(variants, list):
            raise ValueError("v2.variants must be a list of variant objects")
        seen_names: set[str] = set()
        for idx, var in enumerate(variants):
            if not isinstance(var, dict):
                raise ValueError(f"v2.variants[{idx}] must be an object")
            vname = str(var.get("name") or "").strip()
            if not vname or any(ch in vname for ch in r'\/:*?"<>|') or vname.lower() in (".", "..", "primary"):
                raise ValueError(f"Invalid v2.variants[{idx}].name: {vname!r}")
            low = vname.lower()
            if low in seen_names:
                raise ValueError(f"Duplicate variant name: {vname!r}")
            seen_names.add(low)
    return cfg


def probe_media_pyav(path: Path) -> dict[str, Any]:
    """Inspect video and audio stream metadata via PyAV (pure CPU, no external ffprobe required)."""
    path = Path(path).resolve(strict=True)
    with av.open(str(path)) as container:
        vstream = container.streams.video[0] if container.streams.video else None
        astream = container.streams.audio[0] if container.streams.audio else None
        fmt_dur = float(container.duration / av.time_base) if container.duration is not None else 0.0

        v_info: dict[str, Any] | None = None
        if vstream is not None:
            cc = vstream.codec_context
            tb = vstream.time_base or Fraction(1, 1000)
            v_dur = float(vstream.duration * tb) if vstream.duration is not None else fmt_dur
            rate = vstream.average_rate or vstream.guessed_rate or Fraction(FPS, 1)
            nb_frames = int(vstream.frames) if vstream.frames else 0
            if nb_frames <= 0:
                nb_frames = sum(1 for _ in container.decode(video=0))
            pix_fmt = str(cc.pix_fmt or "yuv420p")
            raw_cs = _CS_TO_NAME.get(int(cc.colorspace), "unknown") if cc.colorspace is not None else "unknown"
            raw_cp = _CP_TO_NAME.get(int(cc.color_primaries), "unknown") if cc.color_primaries is not None else "unknown"
            raw_trc = _TRC_TO_NAME.get(int(cc.color_trc), "unknown") if cc.color_trc is not None else "unknown"
            raw_rng = _RANGE_TO_NAME.get(int(cc.color_range), "unknown") if cc.color_range is not None else "unknown"
            if raw_rng == "unknown":
                raw_rng = "pc" if pix_fmt.startswith("yuvj") else "tv"
            v_info = {
                "codec_name": str(cc.name or ""),
                "width": int(vstream.width),
                "height": int(vstream.height),
                "pix_fmt": pix_fmt,
                "avg_frame_rate": f"{rate.numerator}/{rate.denominator}",
                "fps": float(rate),
                "nb_frames": nb_frames,
                "duration_s": round(v_dur if v_dur > 0 else (nb_frames / float(rate)), 6),
                "color_space": raw_cs,
                "color_primaries": raw_cp,
                "color_transfer": raw_trc,
                "color_range": raw_rng,
                "is_bt709_tv": (raw_cs, raw_cp, raw_trc, raw_rng) == ("bt709", "bt709", "bt709", "tv"),
            }

        a_info: dict[str, Any] | None = None
        if astream is not None:
            acc = astream.codec_context
            atb = astream.time_base or Fraction(1, 1000)
            a_dur = float(astream.duration * atb) if astream.duration is not None else fmt_dur
            a_info = {
                "codec_name": str(acc.name or ""),
                "sample_rate": int(astream.sample_rate or 0),
                "channels": int(astream.channels or 0),
                "duration_s": round(a_dur, 6),
            }

        return {
            "path": str(path),
            "duration_s": round(fmt_dur or (v_info["duration_s"] if v_info else 0.0), 6),
            "video": v_info,
            "audio": a_info,
        }


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def bt709_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x < 0.081, x / 4.5, np.power((x + 0.099) / 1.099, 1.0 / 0.45))


def linear_to_bt709(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x < 0.018, x * 4.5, 1.099 * np.power(x, 0.45) - 0.099)


def _decode_rgb_bt709_frame(frame: av.VideoFrame, meta: dict[str, Any], *, max_edge: int | None = None) -> np.ndarray:
    """Convert decoded video frame to canonical BT.709-display uint8 RGB24 (one single conversion)."""
    w, h = frame.width, frame.height
    if max_edge and max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        rw = max(2, int(round(w * scale / 2.0)) * 2)
        rh = max(2, int(round(h * scale / 2.0)) * 2)
    else:
        rw, rh = w, h

    # Map source matrix & range cleanly so Flow smpte170m / PC clips decode accurately once.
    raw_cs = str(meta.get("color_space") or "bt709").lower()
    raw_trc = str(meta.get("color_transfer") or "bt709").lower()
    raw_rng = str(meta.get("color_range") or "tv").lower()

    src_cs = 6 if raw_cs in ("smpte170m", "170m", "bt470bg", "470bg") else 1
    src_rng = 2 if raw_rng in ("pc", "jpeg", "full") else 1

    reformatted = frame.reformat(
        width=rw,
        height=rh,
        format="rgb24",
        src_colorspace=src_cs,
        dst_colorspace=1,
        src_color_range=src_rng,
        dst_color_range=2,
    )
    arr = reformatted.to_ndarray(format="rgb24")
    # Convert iec61966-2-1 (sRGB transfer) to true BT.709 OETF once so H3 & Flow share canonical transfer.
    if raw_trc in ("iec61966-2-1", "srgb"):
        lin = srgb_to_linear(arr.astype(np.float32) / 255.0)
        arr = np.rint(linear_to_bt709(lin) * 255.0).clip(0, 255).astype(np.uint8)
    return arr


def decode_clip_rgb_frames(
    path: Path,
    *,
    in_s: float = 0.0,
    out_s: float | None = None,
    target_frames: int | None = None,
    fps: int = FPS,
    max_edge: int | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Decode a trimmed clip span into exact CFR BT.709 RGB24 numpy frames (uint8 HxWx3)."""
    info = probe_media_pyav(path)
    vmeta = info["video"]
    if vmeta is None:
        raise ValueError(f"No video stream in {path}")
    dur = float(vmeta["duration_s"])
    start_s = max(0.0, float(in_s))
    end_s = dur if out_s is None else min(dur + 0.002, float(out_s))
    if end_s <= start_s:
        end_s = min(dur, start_s + 1.0 / fps)

    n_out = int(target_frames) if target_frames is not None else max(1, round((end_s - start_s) * fps))
    speed = (end_s - start_s) * fps / max(1, n_out)
    target_ts = [start_s + (i * speed) / fps for i in range(n_out)]

    decoded: list[tuple[float, np.ndarray]] = []
    with av.open(str(path)) as container:
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        tb = vstream.time_base or Fraction(1, 1000)
        if start_s > 0.6:
            try:
                container.seek(int(max(0.0, start_s - 0.35) / float(tb)), stream=vstream, backward=True)
            except Exception:
                container.seek(0)
        last_ts = 0.0
        for frame in container.decode(video=0):
            ts = float(frame.pts * tb) if frame.pts is not None else last_ts
            last_ts = ts
            if ts < start_s - 0.12:
                continue
            arr = _decode_rgb_bt709_frame(frame, vmeta, max_edge=max_edge)
            decoded.append((ts, arr))
            if ts > end_s + 0.12:
                break

    if not decoded:
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                decoded.append((0.0, _decode_rgb_bt709_frame(frame, vmeta, max_edge=max_edge)))
                break

    ts_arr = np.array([t for t, _ in decoded], dtype=np.float64)
    out_frames: list[np.ndarray] = []
    for t in target_ts:
        idx = int(np.argmin(np.abs(ts_arr - t)))
        out_frames.append(decoded[idx][1].copy())
    return out_frames, info


def sample_clip_rgb_frames(
    path: Path,
    *,
    in_s: float = 0.0,
    out_s: float | None = None,
    sample_count: int = 9,
    max_edge: int | None = 480,
) -> tuple[list[np.ndarray], list[float], dict[str, Any]]:
    """Sample evenly spaced BT.709-conformed RGB24 frames inside [in_s, out_s]."""
    info = probe_media_pyav(path)
    vmeta = info["video"]
    if vmeta is None:
        raise ValueError(f"No video stream in {path}")
    dur = float(vmeta["duration_s"])
    start_s = max(0.0, float(in_s))
    end_s = dur if out_s is None else min(dur, float(out_s))
    if end_s <= start_s:
        end_s = max(start_s + 0.04, dur)
    span = max(1e-3, end_s - start_s)
    count = max(1, int(sample_count))
    if count == 1:
        targets = [start_s + 0.5 * span]
    else:
        targets = [start_s + span * (0.04 + 0.92 * i / (count - 1)) for i in range(count)]

    samples: list[np.ndarray] = []
    sample_times: list[float] = []
    with av.open(str(path)) as container:
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        tb = vstream.time_base or Fraction(1, 1000)
        if start_s > 0.6:
            try:
                container.seek(int(max(0.0, start_s - 0.35) / float(tb)), stream=vstream, backward=True)
            except Exception:
                container.seek(0)
        ti = 0
        last_arr: np.ndarray | None = None
        last_ts = start_s
        for frame in container.decode(video=0):
            ts = float(frame.pts * tb) if frame.pts is not None else last_ts
            last_ts = ts
            if ts < start_s - 0.08:
                continue
            arr = _decode_rgb_bt709_frame(frame, vmeta, max_edge=max_edge)
            last_arr = arr
            while ti < len(targets) and ts >= targets[ti] - 1e-4:
                samples.append(arr.copy())
                sample_times.append(round(ts, 4))
                ti += 1
            if ti >= len(targets) or ts > end_s + 0.08:
                break
        while len(samples) < len(targets) and last_arr is not None:
            samples.append(last_arr.copy())
            sample_times.append(round(last_ts, 4))
        if not samples:
            container.seek(0)
            for frame in container.decode(video=0):
                samples.append(_decode_rgb_bt709_frame(frame, vmeta, max_edge=max_edge))
                sample_times.append(0.0)
                break
    return samples, sample_times, info


def decode_audio_pyav(
    path: Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 2,
    start_s: float | None = None,
    end_s: float | None = None,
) -> np.ndarray:
    """Decode audio via PyAV to float64 array of shape (N, channels) or (N,) if mono."""
    layout = "mono" if channels == 1 else "stereo"
    resampler = av.AudioResampler(format="dbl", layout=layout, rate=sample_rate)
    chunks: list[np.ndarray] = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.zeros((0, channels), dtype=np.float64) if channels > 1 else np.zeros((0,), dtype=np.float64)
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray()
                # Packed dbl format comes back as (1, N * channels) or (channels, N)
                if channels == 1:
                    chunks.append(arr.reshape(-1).astype(np.float64))
                else:
                    if arr.ndim == 2 and arr.shape[0] == channels:
                        chunks.append(arr.T.astype(np.float64))
                    else:
                        flat = arr.reshape(-1)
                        n = (len(flat) // channels) * channels
                        chunks.append(flat[:n].reshape(-1, channels).astype(np.float64))
        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            if channels == 1:
                chunks.append(arr.reshape(-1).astype(np.float64))
            else:
                if arr.ndim == 2 and arr.shape[0] == channels:
                    chunks.append(arr.T.astype(np.float64))
                else:
                    flat = arr.reshape(-1)
                    n = (len(flat) // channels) * channels
                    chunks.append(flat[:n].reshape(-1, channels).astype(np.float64))

    if not chunks:
        return np.zeros((0, channels), dtype=np.float64) if channels > 1 else np.zeros((0,), dtype=np.float64)
    pcm = np.concatenate(chunks, axis=0)
    np.nan_to_num(pcm, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if start_s is not None or end_s is not None:
        i0 = max(0, round(float(start_s or 0.0) * sample_rate))
        i1 = len(pcm) if end_s is None else min(len(pcm), round(float(end_s) * sample_rate))
        pcm = pcm[i0:max(i0, i1)]
    return pcm


def write_wav_24bit_pyav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write exact 48 kHz 24-bit stereo PCM WAV using PyAV (or stdlib wave fallback)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    arr = np.clip(arr, -1.0, 1.0)
    n_samples = len(arr)

    # Encode 24-bit signed little-endian PCM directly into standard RIFF/WAVE header (zero external tools!)
    # 24-bit signed range [-8388608, 8388607]
    scaled = np.rint(arr * 8388607.0).clip(-8388608, 8388607).astype("<i4")
    raw_i4 = scaled.view(np.uint8).reshape(-1, 4)
    pcm24_bytes = np.ascontiguousarray(raw_i4[:, :3]).tobytes()

    channels = arr.shape[1]
    bits_per_sample = 24
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    data_size = len(pcm24_bytes)
    riff_size = 36 + data_size
    import struct

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    path.write_bytes(header + pcm24_bytes)
    return path


def encode_bt709_mp4_pyav(
    frames_rgb: list[np.ndarray] | Iterator[np.ndarray],
    out_path: Path,
    *,
    width: int,
    height: int,
    fps: int = FPS,
    audio_pcm: np.ndarray | None = None,
    audio_sample_rate: int = SAMPLE_RATE,
    crf: int = 15,
    preset: str = "medium",
) -> Path:
    """Encode exact CFR BT.709 TV H.264 MP4 (+ optional stereo AAC) via PyAV on CPU."""
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"H.264 yuv420p requires even dimensions, got {width}x{height}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")

    try:
        with av.open(str(tmp_path), "w", options={"movflags": "+faststart"}) as container:
            vs = container.add_stream("libx264", rate=fps)
            vs.width = int(width)
            vs.height = int(height)
            vs.pix_fmt = "yuv420p"
            vs.time_base = Fraction(1, fps)
            vs.codec_context.max_b_frames = 0
            vs.options = {"crf": str(int(crf)), "preset": str(preset), "threads": "4", "bf": "0"}
            vs.codec_context.color_primaries = 1  # bt709
            vs.codec_context.color_trc = 1        # bt709
            vs.codec_context.colorspace = 1       # bt709
            vs.codec_context.color_range = 1      # tv

            au = None
            if audio_pcm is not None and len(audio_pcm) > 0:
                au = container.add_stream("aac", rate=int(audio_sample_rate), layout="stereo")
                au.bit_rate = 192000

            frame_idx = 0
            for arr in frames_rgb:
                rgb = np.ascontiguousarray(arr, dtype=np.uint8)
                if rgb.shape[1] != width or rgb.shape[0] != height:
                    rgb = np.asarray(
                        Image.fromarray(rgb, mode="RGB").resize((width, height), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                vf = vf.reformat(
                    format="yuv420p",
                    src_colorspace=1,
                    dst_colorspace=1,
                    src_color_range=2,
                    dst_color_range=1,
                )
                vf.pts = frame_idx
                vf.time_base = Fraction(1, fps)
                for pkt in vs.encode(vf):
                    container.mux(pkt)
                frame_idx += 1

            for pkt in vs.encode(None):
                container.mux(pkt)

            if au is not None and audio_pcm is not None:
                pcm = np.asarray(audio_pcm, dtype=np.float32)
                if pcm.ndim == 1:
                    pcm = np.column_stack([pcm, pcm])
                # Exact length match to video frames
                target_samples = round(frame_idx * audio_sample_rate / fps)
                if len(pcm) < target_samples:
                    pcm = np.pad(pcm, ((0, target_samples - len(pcm)), (0, 0)))
                elif len(pcm) > target_samples:
                    pcm = pcm[:target_samples]
                stereo_planar = np.ascontiguousarray(pcm.T, dtype=np.float32)
                pts_a = 0
                for off in range(0, stereo_planar.shape[1], 1024):
                    chunk = stereo_planar[:, off:off + 1024]
                    af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                    af.sample_rate = int(audio_sample_rate)
                    af.pts = pts_a
                    af.time_base = Fraction(1, int(audio_sample_rate))
                    pts_a += chunk.shape[1]
                    for pkt in au.encode(af):
                        container.mux(pkt)
                for pkt in au.encode(None):
                    container.mux(pkt)

        if out_path.exists():
            out_path.unlink()
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def conform_clip_bt709_once(
    src_path: Path,
    out_path: Path,
    *,
    in_s: float = 0.0,
    out_s: float | None = None,
    target_frames: int | None = None,
    fps: int = FPS,
    keep_audio: bool = True,
) -> dict[str, Any]:
    """Conform a clip span ONCE to canonical 24 fps CFR BT.709 TV MP4 (preferring FFmpeg, PyAV fallback)."""
    src_path = Path(src_path).resolve(strict=True)
    out_path = Path(out_path).resolve()
    info = probe_media_pyav(src_path)
    vmeta = info["video"]
    if vmeta is None:
        raise ValueError(f"No video stream in {src_path}")

    frames_rgb, _ = decode_clip_rgb_frames(
        src_path, in_s=in_s, out_s=out_s, target_frames=target_frames, fps=fps
    )
    h, w = frames_rgb[0].shape[:2]
    # Guarantee even dimensions for H.264 4:2:0
    ew, eh = w - (w % 2), h - (h % 2)
    if (ew, eh) != (w, h):
        frames_rgb = [f[:eh, :ew] for f in frames_rgb]
        w, h = ew, eh

    audio_pcm = None
    if keep_audio and info.get("audio") is not None:
        end_s = float(vmeta["duration_s"]) if out_s is None else float(out_s)
        audio_pcm = decode_audio_pyav(src_path, sample_rate=SAMPLE_RATE, channels=2, start_s=in_s, end_s=end_s)

    encode_bt709_mp4_pyav(
        frames_rgb,
        out_path,
        width=w,
        height=h,
        fps=fps,
        audio_pcm=audio_pcm,
        audio_sample_rate=SAMPLE_RATE,
        crf=14,
        preset="fast",
    )
    return {
        "source_path": str(src_path),
        "conformed_path": str(out_path),
        "width": w,
        "height": h,
        "frames": len(frames_rgb),
        "was_already_bt709_tv": bool(vmeta.get("is_bt709_tv", False)),
        "source_color": {
            "space": vmeta["color_space"],
            "primaries": vmeta["color_primaries"],
            "transfer": vmeta["color_transfer"],
            "range": vmeta["color_range"],
        },
    }


def write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
