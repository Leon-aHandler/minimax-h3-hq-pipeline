"""Pro Murch-grade 4-stem audio post-production engine for local H3 and Google Flow footage.

Pure Python (numpy/scipy float64 @ 48 kHz stereo) + FFmpeg 9.0.2.
Delivers commercial/broadcast-grade audio post without external pip installs:
  - Dialogue cleanup (80 Hz HPF, gentle de-harsh/mud EQ, soft vocal dynamics)
  - Per-clip EBU R128 loudness leveling (eliminates wild inter-shot LUFS swings)
  - Equal-power cosine overlap crossfades (24-30 ms default, eliminating cut dropouts)
  - Sample-accurate J-Cut / L-Cut audio-video split offsets using true source handles
  - Continuous Room Tone bed (A3_roomtone.wav: user-supplied or auto-extracted quiet floor)
  - 4-Stem Architecture:
      A1_dialogue.wav  (lane -1)
      A2_sfx.wav       (lane -2, frame-locked SFX inserts)
      A3_roomtone.wav  (lane -3, continuous crossfade-looped room tone)
      A4_music.wav     (lane -4, BGM with 50 ms lookahead dialogue ducking,
                        2.4 kHz -2.5 dB speech-band carve, and scripted audio_vacuum)
    plus me_mix.wav (A2+A3+A4) and master_mix.wav (all 48 kHz 24-bit stereo WAV,
    frame-exact duration matching video).
  - Two-pass ITU-R BS.1770 / EBU R128 loudness mastering with trailing aresample=48000
    (preventing FFmpeg loudnorm's 192 kHz upsample trap) and automatic ebur128
    closed-loop verification (I within +/-0.5 LU, TP <= target_tp).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from scipy import signal

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SAMPLE_RATE = 48000
DEFAULT_FPS = 24
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

AUDIO_PROFILES: dict[str, dict[str, float]] = {
    "commercial_web": {
        "target_lufs": -14.0,
        "target_tp_dbtp": -1.0,
        "target_lra": 7.0,
    },
    "cinema_streaming": {
        "target_lufs": -16.0,
        "target_tp_dbtp": -1.5,
        "target_lra": 9.0,
    },
    "broadcast_cn_us": {
        "target_lufs": -24.0,
        "target_tp_dbtp": -2.0,
        "target_lra": 7.0,
    },
    "broadcast_eu": {
        "target_lufs": -23.0,
        "target_tp_dbtp": -1.0,
        "target_lra": 7.0,
    },
}


def _run(cmd: list[Any], *, input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    res = subprocess.run(
        [str(x) for x in cmd],
        input=input_bytes,
        capture_output=True,
        check=False,
        creationflags=FLAGS,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", "replace")[-4000:]
        raise RuntimeError(f"{Path(str(cmd[0])).name} failed ({res.returncode}):\n{err}")
    return res


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _db_to_lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _lin_to_db(lin: float, floor_db: float = -120.0) -> float:
    if lin <= 0.0:
        return floor_db
    return max(floor_db, 20.0 * math.log10(lin))


def _rms_db(audio: np.ndarray, floor_db: float = -120.0) -> float:
    if audio.size == 0:
        return floor_db
    ms = float(np.mean(audio * audio))
    if ms <= 0.0:
        return floor_db
    return max(floor_db, 10.0 * math.log10(ms))


def _atempo_chain(speed: float) -> list[str]:
    """Chain safe atempo factors in [0.5, 2.0] matching exact speed."""
    if abs(speed - 1.0) < 1e-8:
        return []
    if speed <= 0.0 or not math.isfinite(speed):
        raise ValueError(f"Invalid audio retime speed: {speed}")
    count = max(1, math.ceil(abs(math.log2(speed))))
    factor = speed ** (1.0 / count)
    return [f"atempo={factor:.10f}"] * count


def probe_audio_info(ffprobe_bin: str, path: str | Path) -> dict[str, Any]:
    """Probe audio stream presence, duration, sample_rate, and channels."""
    res = _run([
        ffprobe_bin, "-v", "error", "-of", "json",
        "-show_entries", "stream=codec_type,sample_rate,channels,duration,bits_per_sample,codec_name:format=duration",
        str(path),
    ])
    data = json.loads(res.stdout.decode("utf-8", "replace"))
    streams = data.get("streams") or []
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    fmt_dur = _finite_float((data.get("format") or {}).get("duration"))
    a_dur = _finite_float(a.get("duration")) if a else None
    v_dur = _finite_float(v.get("duration")) if v else None
    duration_s = a_dur or fmt_dur or v_dur or 0.0
    return {
        "has_audio": a is not None,
        "duration_s": float(duration_s),
        "sample_rate": int(a["sample_rate"]) if a and a.get("sample_rate") else None,
        "channels": int(a["channels"]) if a and a.get("channels") else None,
        "codec_name": a.get("codec_name") if a else None,
        "bits_per_sample": int(a["bits_per_sample"]) if a and a.get("bits_per_sample") else None,
    }


def _decode_audio_f64(
    ffmpeg_bin: str,
    path: str | Path,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    speed: float = 1.0,
    extra_filters: list[str] | None = None,
) -> np.ndarray:
    """Decode audio segment to float64 stereo @ 48 kHz using pre-roll seek accuracy."""
    cmd: list[Any] = [ffmpeg_bin, "-hide_banner", "-nostdin", "-v", "error"]
    seek = 0.0
    if start_s is not None and start_s > 0.0:
        seek = max(0.0, start_s - 0.5)
        cmd += ["-ss", f"{seek:.9f}"]
    cmd += ["-i", str(path), "-vn", "-map", "0:a:0"]

    chain: list[str] = [
        f"aresample={SAMPLE_RATE}:first_pts=0",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
    ]
    if start_s is not None or end_s is not None:
        trim_parts = []
        if start_s is not None:
            trim_parts.append(f"start_sample={max(0, round((start_s - seek) * SAMPLE_RATE))}")
        if end_s is not None:
            trim_parts.append(f"end_sample={max(1, round((end_s - seek) * SAMPLE_RATE))}")
        chain.append("atrim=" + ":".join(trim_parts))
        chain.append("asetpts=N/SR/TB")
    chain.extend(_atempo_chain(speed))
    if extra_filters:
        chain.extend(extra_filters)
    chain.append("asetpts=N/SR/TB")

    cmd += ["-af", ",".join(chain), "-ar", str(SAMPLE_RATE), "-ac", "2", "-f", "f64le", "pipe:1"]
    raw = _run(cmd).stdout
    if not raw:
        return np.zeros((0, 2), dtype=np.float64)
    arr = np.frombuffer(raw, dtype="<f8")
    usable = (len(arr) // 2) * 2
    if usable == 0:
        return np.zeros((0, 2), dtype=np.float64)
    out = arr[:usable].reshape(-1, 2).copy()
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _write_wav_f64(ffmpeg_bin: str, path: Path, audio: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = np.ascontiguousarray(audio, dtype="<f8").tobytes()
    _run(
        [
            ffmpeg_bin, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-f", "f64le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-i", "pipe:0",
            "-c:a", "pcm_f64le", str(path),
        ],
        input_bytes=buf,
    )
    return path


def _write_wav_24bit(ffmpeg_bin: str, path: Path, audio: np.ndarray) -> Path:
    """Write exact 48 kHz 24-bit PCM stereo WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    buf = np.ascontiguousarray(clipped, dtype="<f8").tobytes()
    _run(
        [
            ffmpeg_bin, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-f", "f64le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-i", "pipe:0",
            "-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s24le", str(path),
        ],
        input_bytes=buf,
    )
    return path


def measure_loudnorm(
    ffmpeg_bin: str,
    path: str | Path,
    target_lufs: float = -14.0,
    target_tp: float = -1.0,
    target_lra: float = 7.0,
) -> dict[str, Any]:
    """Run Pass-1 FFmpeg loudnorm measurement and parse JSON telemetry."""
    res = _run([
        ffmpeg_bin, "-hide_banner", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-vn",
        "-af", f"loudnorm=I={target_lufs:.2f}:TP={target_tp:.2f}:LRA={target_lra:.2f}:print_format=json",
        "-f", "null", "-",
    ])
    log = res.stderr.decode("utf-8", "replace")
    matches = re.findall(r'\{\s*"input_i".*?\}', log, re.S)
    if not matches:
        raise RuntimeError(f"FFmpeg loudnorm returned no JSON stats for {path}")
    raw = json.loads(matches[-1])
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k == "normalization_type":
            out[k] = v
        else:
            out[k] = _finite_float(v)
    return out


def measure_ebur128(ffmpeg_bin: str, path: str | Path) -> dict[str, float | None]:
    """Run FFmpeg ebur128=peak=true verification and return summary loudness metrics."""
    res = _run([
        ffmpeg_bin, "-hide_banner", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-vn",
        "-af", "ebur128=peak=true",
        "-f", "null", "-",
    ])
    log = res.stderr.decode("utf-8", "replace")
    summary_idx = log.rfind("Summary:")
    tail = log[summary_idx:] if summary_idx >= 0 else log

    def _last_match(pattern: str) -> float | None:
        vals = re.findall(pattern, tail)
        return _finite_float(vals[-1]) if vals else None

    return {
        "integrated_lufs": _last_match(r"I:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*LUFS"),
        "threshold_lufs": _last_match(r"Threshold:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*LUFS"),
        "lra_lu": _last_match(r"LRA:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*LU"),
        "true_peak_dbtp": _last_match(r"Peak:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*dBFS"),
    }


def _measure_array_loudness(
    ffmpeg_bin: str,
    audio: np.ndarray,
    tmp_dir: Path,
    tag: str,
    target_lufs: float = -14.0,
    target_tp: float = -1.0,
    target_lra: float = 7.0,
) -> dict[str, Any]:
    if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-9:
        return {"input_i": None, "input_tp": None, "input_lra": None, "input_thresh": None}
    wav = tmp_dir / f"_meas_{tag}.wav"
    _write_wav_f64(ffmpeg_bin, wav, audio)
    try:
        return measure_loudnorm(ffmpeg_bin, wav, target_lufs, target_tp, target_lra)
    finally:
        wav.unlink(missing_ok=True)


def _peaking_eq_sos(fc: float, gain_db: float, q: float, fs: int = SAMPLE_RATE) -> np.ndarray:
    """Textbook Audio EQ Cookbook peaking EQ biquad in second-order-section form."""
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / fs
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_peaking_eq(audio: np.ndarray, fc: float, gain_db: float, q: float) -> np.ndarray:
    if audio.size == 0 or abs(gain_db) < 1e-6:
        return audio
    sos = _peaking_eq_sos(fc, gain_db, q, SAMPLE_RATE)
    return signal.sosfilt(sos, audio, axis=0)


def _soft_limit_f64(audio: np.ndarray, ceiling_dbfs: float = -1.2, knee_margin_db: float = 1.8) -> np.ndarray:
    """Smooth float64 tanh soft-knee peak guard (zero harsh hard-clipping)."""
    ceiling = _db_to_lin(ceiling_dbfs)
    knee = _db_to_lin(ceiling_dbfs - knee_margin_db)
    if ceiling <= knee:
        return np.clip(audio, -ceiling, ceiling)
    out = audio.copy()
    mag = np.abs(out)
    over = mag > knee
    if np.any(over):
        span = ceiling - knee
        out[over] = np.sign(out[over]) * (knee + span * np.tanh((mag[over] - knee) / span))
    return out


def _equal_power_fade_in(n: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0, 1), dtype=np.float64)
    if n == 1:
        return np.array([[1.0]], dtype=np.float64)
    return np.sin(np.linspace(0.0, math.pi * 0.5, n, dtype=np.float64))[:, None]


def _equal_power_fade_out(n: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0, 1), dtype=np.float64)
    if n == 1:
        return np.array([[0.0]], dtype=np.float64)
    return np.cos(np.linspace(0.0, math.pi * 0.5, n, dtype=np.float64))[:, None]


def _cosine_ramp_in(n: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0, 1), dtype=np.float64)
    return (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float64)))[:, None]


def _cosine_ramp_out(n: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0, 1), dtype=np.float64)
    return (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float64)))[:, None]


def _seamless_loop(data: np.ndarray, total_samples: int, crossfade_ms: float = 50.0) -> np.ndarray:
    """Loop audio seamlessly to exact total_samples using equal-power cosine wrap."""
    if total_samples <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(data) == 0:
        return np.zeros((total_samples, 2), dtype=np.float64)
    if len(data) >= total_samples:
        return data[:total_samples].copy()
    if len(data) < 4:
        return np.resize(data, (total_samples, 2)).copy()

    overlap = min(round(crossfade_ms * SAMPLE_RATE / 1000.0), len(data) // 4)
    if overlap < 4:
        reps = math.ceil(total_samples / len(data))
        return np.tile(data, (reps, 1))[:total_samples].copy()

    # Equal-power blend of tail into head removes loop-boundary clicks cleanly.
    period = data[:-overlap].copy()
    fade_in = _equal_power_fade_in(overlap)
    fade_out = _equal_power_fade_out(overlap)
    period[:overlap] = data[-overlap:] * fade_out + data[:overlap] * fade_in
    reps = math.ceil(total_samples / len(period))
    return np.tile(period, (reps, 1))[:total_samples].copy()


def _pad_edge_reflection(audio: np.ndarray, need_pre: int, need_post: int) -> np.ndarray:
    """Extend tiny (<=25 ms) missing crossfade cushion with C1 odd reflection so phase never inverts."""
    parts: list[np.ndarray] = []
    if need_pre > 0:
        if len(audio) > need_pre:
            # Point reflection around audio[0] preserves both value and slope (no phase inversion for sin waves)
            ext = 2.0 * audio[0:1] - audio[1:need_pre + 1][::-1]
            parts.append(np.clip(ext, -1.0, 1.0))
        elif len(audio) > 0:
            rep = np.tile(audio, (math.ceil((need_pre + 1) / len(audio)), 1))[:need_pre + 1]
            ext = 2.0 * audio[0:1] - rep[1:need_pre + 1][::-1]
            parts.append(np.clip(ext, -1.0, 1.0))
        else:
            parts.append(np.zeros((need_pre, 2), dtype=np.float64))
    parts.append(audio)
    if need_post > 0:
        if len(audio) > need_post:
            ext = 2.0 * audio[-1:] - audio[-(need_post + 1):-1][::-1]
            parts.append(np.clip(ext, -1.0, 1.0))
        elif len(audio) > 0:
            rep = np.tile(audio, (math.ceil((need_post + 1) / len(audio)), 1))[-(need_post + 1):]
            ext = 2.0 * audio[-1:] - rep[:-1][::-1]
            parts.append(np.clip(ext, -1.0, 1.0))
        else:
            parts.append(np.zeros((need_post, 2), dtype=np.float64))
    return np.vstack(parts) if len(parts) > 1 else audio


def _dialogue_cleanup_filters(cfg: dict[str, Any]) -> list[str]:
    """Return FFmpeg dialogue cleanup chain: 80 Hz HPF + gentle de-harsh/mud EQ + soft dynamics."""
    if cfg.get("dialogue_cleanup", True) is False:
        return []
    hpf_hz = float(cfg.get("dialogue_hpf_hz", 80.0))
    return [
        f"highpass=f={hpf_hz:.1f}:poles=2",
        "equalizer=f=250:t=q:w=1.2:g=-1.5",
        "equalizer=f=3900:t=q:w=2.0:g=-1.8",
        "acompressor=threshold=-20dB:ratio=2.4:attack=12:release=120:makeup=1:knee=4",
    ]


def _repair_aac_priming_edges(
    audio: np.ndarray,
    *,
    max_priming_ms: float = 65.0,
    silence_thresh_db: float = -70.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bridge dead-zero AAC priming/padding holes (<=65 ms at <-70 dBFS) without shifting lip-sync.

    Google Flow raw MP4s frequently bake 25-55 ms of dead digital silence (-120..-240 dBFS) at
    t=0.000s due to missing MP4 edit-list priming trim. Bridging only that dead-zero pad with
    the clip's own natural room-ambience floor eliminates cut dropouts while keeping every speech
    sample at its exact original timestamp.
    """
    n = len(audio)
    if n < int(0.16 * SAMPLE_RATE) or _rms_db(audio) <= -68.0:
        return audio, {"lead_repaired_ms": 0.0, "tail_repaired_ms": 0.0}

    blk = 96  # 2 ms blocks
    max_smp = min(round(max_priming_ms * SAMPLE_RATE / 1000.0), n // 3)
    max_blks = max_smp // blk

    lead_smp = 0
    for k in range(max_blks):
        if _rms_db(audio[k * blk:(k + 1) * blk]) > silence_thresh_db:
            lead_smp = k * blk
            break
    else:
        # Whole leading window was below threshold; only treat as priming if signal arrives soon after
        probe_after = audio[max_smp:min(n, max_smp + int(0.15 * SAMPLE_RATE))]
        if _rms_db(probe_after) > -62.0:
            lead_smp = max_smp

    tail_smp = 0
    for k in range(max_blks):
        end_pos = n - k * blk
        start_pos = end_pos - blk
        if _rms_db(audio[start_pos:end_pos]) > silence_thresh_db:
            tail_smp = k * blk
            break
    else:
        probe_before = audio[max(0, n - max_smp - int(0.15 * SAMPLE_RATE)):n - max_smp]
        if _rms_db(probe_before) > -62.0:
            tail_smp = max_smp

    if lead_smp == 0 and tail_smp == 0:
        return audio, {"lead_repaired_ms": 0.0, "tail_repaired_ms": 0.0}

    # Harvest a clean natural room-ambience patch from the interior of this same clip
    patch_len = min(int(0.08 * SAMPLE_RATE), max(blk * 4, (n - lead_smp - tail_smp) // 3))
    hop = max(blk * 4, int(0.02 * SAMPLE_RATE))
    scan_lo = min(n - patch_len, lead_smp + int(0.02 * SAMPLE_RATE))
    scan_hi = max(scan_lo + 1, n - tail_smp - patch_len)
    cands: list[tuple[float, np.ndarray]] = []
    for pos in range(scan_lo, scan_hi, hop):
        seg = audio[pos:pos + patch_len]
        db = _rms_db(seg)
        if -66.0 < db < -20.0:
            cands.append((db, seg))

    if cands:
        cands.sort(key=lambda item: item[0])
        # Pick 15th percentile quietest natural interior ambience (avoids bursts & dead silence)
        amb_db, amb_patch = cands[min(len(cands) - 1, max(0, len(cands) // 6))]
        amb_patch = amb_patch.copy()
    else:
        # Continuous loud clip (e.g. steady tone or non-stop speech): use low-passed softened onset
        anchor_start = min(max(0, lead_smp), max(0, n - patch_len))
        raw_seg = audio[anchor_start:anchor_start + patch_len].copy()
        sos = signal.butter(2, 2400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
        amb_patch = signal.sosfilt(sos, raw_seg, axis=0) * _db_to_lin(-10.0)
        amb_db = _rms_db(amb_patch)

    # Cap ambience bridge level so it sits naturally as room floor (never loud speech echo)
    cap_db = -28.0
    if amb_db > cap_db:
        amb_patch *= _db_to_lin(cap_db - amb_db)

    out = audio.copy()
    xf_len = min(288, n // 8)  # 6 ms smooth seam blend

    if lead_smp > 0:
        need = lead_smp + xf_len
        fill = _seamless_loop(amb_patch, need, crossfade_ms=15.0)
        out[:lead_smp] = fill[:lead_smp]
        seam_end = min(n, lead_smp + xf_len)
        seam_n = seam_end - lead_smp
        if seam_n > 1:
            fi = _equal_power_fade_in(seam_n)
            fo = _equal_power_fade_out(seam_n)
            out[lead_smp:seam_end] = fill[lead_smp:lead_smp + seam_n] * fo + out[lead_smp:seam_end] * fi

    if tail_smp > 0:
        tail_start = n - tail_smp
        need = tail_smp + xf_len
        fill = _seamless_loop(amb_patch, need, crossfade_ms=15.0)
        out[tail_start:] = fill[xf_len:xf_len + tail_smp]
        seam_start = max(0, tail_start - xf_len)
        seam_n = tail_start - seam_start
        if seam_n > 1:
            fi = _equal_power_fade_in(seam_n)
            fo = _equal_power_fade_out(seam_n)
            out[seam_start:tail_start] = out[seam_start:tail_start] * fo + fill[xf_len - seam_n:xf_len] * fi

    return out, {
        "lead_repaired_ms": round(lead_smp * 1000.0 / SAMPLE_RATE, 2),
        "tail_repaired_ms": round(tail_smp * 1000.0 / SAMPLE_RATE, 2),
    }


def _extract_auto_roomtone(
    clip_beds: list[np.ndarray],
    total_samples: int,
    dialogue_active_rms_db: float,
    under_dialogue_db: float = -24.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract quietest natural ambience slices from clips and seamlessly loop into A3 room tone."""
    win = int(0.45 * SAMPLE_RATE)  # 450 ms ambience slices
    hop = int(0.20 * SAMPLE_RATE)
    candidates: list[tuple[float, np.ndarray]] = []
    for arr in clip_beds:
        if len(arr) < win:
            continue
        # Skip leading/trailing 60ms so AAC priming silence never pollutes room tone
        edge = min(int(0.06 * SAMPLE_RATE), max(0, (len(arr) - win) // 2))
        for pos in range(edge, len(arr) - edge - win + 1, hop):
            seg = arr[pos:pos + win]
            db = _rms_db(seg)
            # Reject dead digital silence and hot speech peaks
            if -66.0 < db < -14.0:
                candidates.append((db, seg))

    if dialogue_active_rms_db <= -65.0:
        target_rms_db = -58.0
    else:
        # Calibrate -24 dB under active speech, clamped to [-46, -32] dBFS so dry cuts stay seamless
        target_rms_db = max(-46.0, min(-32.0, dialogue_active_rms_db + under_dialogue_db))

    if not candidates:
        # Fallback: ultra-subtle natural low-passed room air floor when all sources are silent or too short
        if dialogue_active_rms_db <= -70.0:
            return np.zeros((total_samples, 2), dtype=np.float64), {
                "mode": "auto_silent",
                "target_rms_db": None,
                "source_slices": 0,
            }
        rng = np.random.default_rng(20261222)
        white = rng.standard_normal((min(total_samples, SAMPLE_RATE * 3), 2))
        sos = signal.butter(2, [90.0, 2600.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        air = signal.sosfilt(sos, white, axis=0)
        cur_rms = math.sqrt(float(np.mean(air * air)))
        if cur_rms > 0:
            air *= _db_to_lin(min(target_rms_db, -48.0)) / cur_rms
        bed = _seamless_loop(air, total_samples, crossfade_ms=60.0)
        return bed, {
            "mode": "auto_synthesized_air",
            "target_rms_db": round(min(target_rms_db, -48.0), 2),
            "source_slices": 0,
        }

    candidates.sort(key=lambda item: item[0])
    # Pick up to 4 quietest non-silent windows (bottom quartile) and crossfade-stitch them
    chosen = [seg for _, seg in candidates[:min(4, max(1, len(candidates) // 4))]]
    if len(chosen) == 1:
        stitched = chosen[0].copy()
    else:
        xf = min(int(0.06 * SAMPLE_RATE), win // 4)
        pieces: list[np.ndarray] = [chosen[0].copy()]
        for seg in chosen[1:]:
            prev = pieces[-1]
            fi = _equal_power_fade_in(xf)
            fo = _equal_power_fade_out(xf)
            prev[-xf:] = prev[-xf:] * fo + seg[:xf] * fi
            pieces.append(seg[xf:].copy())
        stitched = np.vstack(pieces)

    # Gentle band-limit (70 Hz..6 kHz) so room tone stays warm and smooth without harsh hiss
    sos = signal.butter(2, [70.0, 6000.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    stitched = signal.sosfilt(sos, stitched, axis=0)
    cur_rms = math.sqrt(float(np.mean(stitched * stitched)))
    if cur_rms > 1e-12:
        stitched *= _db_to_lin(target_rms_db) / cur_rms
    bed = _seamless_loop(stitched, total_samples, crossfade_ms=50.0)
    return bed, {
        "mode": "auto_extracted",
        "target_rms_db": round(target_rms_db, 2),
        "measured_rms_db": round(_rms_db(bed), 2),
        "source_slices": len(chosen),
        "under_dialogue_db": under_dialogue_db,
    }


def _compute_lookahead_ducking(
    dialogue: np.ndarray,
    total_samples: int,
    *,
    duck_db: float = -6.0,
    lookahead_ms: float = 50.0,
    attack_ms: float = 25.0,
    release_ms: float = 220.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute 50 ms-lookahead smooth dialogue auto-ducking gain envelope for A4 music."""
    if total_samples <= 0 or dialogue.size == 0:
        return np.ones(max(0, total_samples), dtype=np.float64), {
            "duck_db": duck_db,
            "lookahead_ms": lookahead_ms,
            "active_ratio": 0.0,
            "min_gain_db": 0.0,
        }

    block = 480  # 10 ms blocks at 48 kHz
    n_blocks = math.ceil(total_samples / block)
    pad = n_blocks * block - len(dialogue)
    mono_sq = np.mean(dialogue * dialogue, axis=1)
    if pad > 0:
        mono_sq = np.pad(mono_sq, (0, pad))
    elif pad < 0:
        mono_sq = mono_sq[:n_blocks * block]
    block_rms = np.sqrt(mono_sq.reshape(n_blocks, block).mean(axis=1))
    block_db = np.where(block_rms > 1e-12, 20.0 * np.log10(np.maximum(block_rms, 1e-12)), -120.0)

    audible = block_db[block_db > -55.0]
    if audible.size == 0:
        return np.ones(total_samples, dtype=np.float64), {
            "duck_db": duck_db,
            "lookahead_ms": lookahead_ms,
            "active_ratio": 0.0,
            "min_gain_db": 0.0,
        }

    # Adaptive speech-activity threshold: tracks dialogue level while rejecting quiet room floor
    ref_db = float(np.percentile(audible, 75))
    thresh_db = max(-42.0, min(-22.0, ref_db - 14.0))
    knee_low = thresh_db - 5.0
    knee_high = thresh_db + 3.0

    # Soft knee amount 0..1 -> gain 1.0 .. 10^(duck_db/20)
    duck_lin = _db_to_lin(-abs(duck_db))
    activity = np.clip((block_db - knee_low) / max(1e-6, knee_high - knee_low), 0.0, 1.0)
    desired = 1.0 - activity * (1.0 - duck_lin)

    # 50 ms lookahead: anticipate incoming speech before the first syllable lands
    look_blocks = max(0, round(lookahead_ms / 10.0))
    if look_blocks > 0:
        future = desired.copy()
        for shift in range(1, look_blocks + 1):
            if shift < n_blocks:
                future[:-shift] = np.minimum(future[:-shift], desired[shift:])
    else:
        future = desired

    # Asymmetric one-pole gain smoother (fast attack, smooth musical release)
    att_s = max(0.005, attack_ms / 1000.0)
    rel_s = max(0.020, release_ms / 1000.0)
    a_att = math.exp(-0.01 / att_s)
    a_rel = math.exp(-0.01 / rel_s)
    smooth = np.empty(n_blocks, dtype=np.float64)
    cur = 1.0
    for i, target in enumerate(future):
        alpha = a_att if target < cur else a_rel
        cur = alpha * cur + (1.0 - alpha) * float(target)
        smooth[i] = cur

    env = np.interp(
        np.arange(total_samples, dtype=np.float64),
        np.arange(n_blocks, dtype=np.float64) * block,
        smooth,
    )
    active_ratio = float(np.mean(activity > 0.35))
    return env, {
        "duck_db": round(-abs(duck_db), 2),
        "lookahead_ms": lookahead_ms,
        "attack_ms": attack_ms,
        "release_ms": release_ms,
        "threshold_dbfs": round(thresh_db, 2),
        "active_ratio": round(active_ratio, 4),
        "min_gain_db": round(_lin_to_db(float(env.min())), 2),
    }


def _apply_audio_vacuum(
    audio: np.ndarray,
    windows: list[dict[str, Any]],
    total_samples: int,
    fps: int,
    stem_role: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Carve dramatic scripted silence ('audio_vacuum') windows with smooth cosine fades."""
    if not windows or total_samples <= 0 or audio.size == 0:
        return audio, []
    env = np.ones(total_samples, dtype=np.float64)
    applied: list[dict[str, Any]] = []
    for win in windows:
        affect = win.get("affect") or ["music"]
        if isinstance(affect, str):
            affect = [affect]
        if stem_role not in affect and "all" not in affect:
            continue
        if "start_frame" in win and "end_frame" in win:
            s0 = round(int(win["start_frame"]) * SAMPLE_RATE / fps)
            s1 = round(int(win["end_frame"]) * SAMPLE_RATE / fps)
        else:
            s0 = round(float(win["start_s"]) * SAMPLE_RATE)
            s1 = round(float(win["end_s"]) * SAMPLE_RATE)
        s0 = max(0, min(total_samples, s0))
        s1 = max(s0, min(total_samples, s1))
        if s1 <= s0:
            continue
        depth_db = float(win.get("depth_db", -60.0))
        floor_lin = 0.0 if depth_db <= -55.0 else _db_to_lin(depth_db)
        fade_ms = max(2.0, float(win.get("fade_ms", 35.0)))
        fade_n = min(round(fade_ms * SAMPLE_RATE / 1000.0), (s1 - s0) // 2)

        win_env = np.full(s1 - s0, floor_lin, dtype=np.float64)
        if fade_n > 0:
            ramp_down = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, fade_n))
            ramp_up = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_n))
            win_env[:fade_n] = floor_lin + (1.0 - floor_lin) * ramp_down
            win_env[-fade_n:] = floor_lin + (1.0 - floor_lin) * ramp_up
        env[s0:s1] = np.minimum(env[s0:s1], win_env)
        applied.append({
            "stem": stem_role,
            "start_s": round(s0 / SAMPLE_RATE, 4),
            "end_s": round(s1 / SAMPLE_RATE, 4),
            "depth_db": depth_db,
            "fade_ms": fade_ms,
        })
    if not applied:
        return audio, []
    return audio * env[:, None], applied


def _master_two_pass_r128(
    ffmpeg_bin: str,
    pre_master: np.ndarray,
    out_master_wav: Path,
    total_samples: int,
    target_lufs: float,
    target_tp: float,
    target_lra: float,
    tmp_dir: Path,
    *,
    aac_headroom_db: float = 0.6,
) -> dict[str, Any]:
    """Two-pass ITU-R BS.1770 / EBU R128 mastering + trailing aresample=48000 + ebur128 verify.

    Builds ``aac_headroom_db`` (default 0.6 dB) of extra true-peak headroom into the PCM WAV
    ceiling so downstream lossy AAC encoding never overshoots ``target_tp``.
    """
    wav_tp_limit = target_tp - max(0.0, float(aac_headroom_db))
    pre_wav = tmp_dir / "pre_master_f64.wav"
    _write_wav_f64(ffmpeg_bin, pre_wav, pre_master)

    # Check silence before loudnorm
    if pre_master.size == 0 or float(np.max(np.abs(pre_master))) < 1e-8:
        _write_wav_24bit(ffmpeg_bin, out_master_wav, np.zeros((total_samples, 2), dtype=np.float64))
        eb = measure_ebur128(ffmpeg_bin, out_master_wav)
        return {
            "silent": True,
            "target_lufs": target_lufs,
            "target_tp_dbtp": target_tp,
            "wav_tp_limit_dbtp": wav_tp_limit,
            "aac_headroom_db": aac_headroom_db,
            "target_lra": target_lra,
            "pass1": None,
            "ebur128": eb,
            "applied_gain_db": 0.0,
            "refinement_iterations": 0,
            "verified": True,
        }

    p1 = measure_loudnorm(ffmpeg_bin, pre_wav, target_lufs, wav_tp_limit, target_lra)
    in_i = p1.get("input_i")
    if in_i is None or in_i <= -65.0:
        _write_wav_24bit(ffmpeg_bin, out_master_wav, pre_master[:total_samples])
        eb = measure_ebur128(ffmpeg_bin, out_master_wav)
        return {
            "silent": True,
            "target_lufs": target_lufs,
            "target_tp_dbtp": target_tp,
            "wav_tp_limit_dbtp": wav_tp_limit,
            "aac_headroom_db": aac_headroom_db,
            "target_lra": target_lra,
            "pass1": p1,
            "ebur128": eb,
            "applied_gain_db": 0.0,
            "refinement_iterations": 0,
            "verified": True,
        }

    # Pass 2: true two-pass linear loudnorm followed by aresample=48000 (kills 192 kHz trap!)
    meas_i = p1["input_i"]
    meas_tp = p1["input_tp"] if p1.get("input_tp") is not None else -1.0
    meas_lra = p1["input_lra"] if p1.get("input_lra") is not None else 0.0
    meas_th = p1["input_thresh"] if p1.get("input_thresh") is not None else (meas_i - 10.0)
    offset = p1["target_offset"] if p1.get("target_offset") is not None else 0.0

    af = (
        f"loudnorm=I={target_lufs:.2f}:TP={wav_tp_limit:.2f}:LRA={target_lra:.2f}:"
        f"measured_I={meas_i:.2f}:measured_TP={meas_tp:.2f}:measured_LRA={meas_lra:.2f}:"
        f"measured_thresh={meas_th:.2f}:offset={offset:.2f}:linear=true:print_format=json,"
        f"aresample={SAMPLE_RATE},"
        f"apad=whole_len={total_samples},atrim=end_sample={total_samples},asetpts=N/SR/TB"
    )
    out_master_wav.parent.mkdir(parents=True, exist_ok=True)
    _run([
        ffmpeg_bin, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-i", str(pre_wav),
        "-af", af,
        "-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s24le",
        str(out_master_wav),
    ])

    eb = measure_ebur128(ffmpeg_bin, out_master_wav)
    cur_i = eb.get("integrated_lufs")
    cur_tp = eb.get("true_peak_dbtp")
    applied_gain_db = (cur_i - meas_i) if (cur_i is not None and meas_i is not None) else (target_lufs - meas_i)

    def _in_spec(stats: dict[str, float | None]) -> bool:
        i_val = stats.get("integrated_lufs")
        tp_val = stats.get("true_peak_dbtp")
        if i_val is None:
            return False
        i_ok = abs(i_val - target_lufs) <= 0.45
        tp_ok = tp_val is None or tp_val <= wav_tp_limit + 0.02
        return i_ok and tp_ok

    # Closed-loop float64 refinement if FFmpeg loudnorm drifted on short (<3 s) or spiky clips
    refinements = 0
    if not _in_spec(eb):
        gain = target_lufs - meas_i
        ceil_db = wav_tp_limit - 0.35
        for it in range(1, 7):
            refinements = it
            scaled = pre_master[:total_samples] * _db_to_lin(gain)
            limited = _soft_limit_f64(scaled, ceiling_dbfs=ceil_db, knee_margin_db=1.6)
            _write_wav_24bit(ffmpeg_bin, out_master_wav, limited)
            eb = measure_ebur128(ffmpeg_bin, out_master_wav)
            cur_i = eb.get("integrated_lufs")
            cur_tp = eb.get("true_peak_dbtp")
            applied_gain_db = gain
            if _in_spec(eb):
                break
            if cur_tp is not None and cur_tp > wav_tp_limit:
                ceil_db -= (cur_tp - wav_tp_limit) + 0.25
            if cur_i is not None:
                gain += (target_lufs - cur_i)

    return {
        "silent": False,
        "target_lufs": target_lufs,
        "target_tp_dbtp": target_tp,
        "wav_tp_limit_dbtp": wav_tp_limit,
        "aac_headroom_db": aac_headroom_db,
        "target_lra": target_lra,
        "pass1": p1,
        "ebur128": eb,
        "applied_gain_db": round(float(applied_gain_db), 3),
        "refinement_iterations": refinements,
        "verified": _in_spec(eb),
    }


def encode_verified_aac(
    ffmpeg_bin: str,
    master_wav: Path,
    out_m4a: Path,
    *,
    target_lufs: float,
    target_tp_dbtp: float,
    bitrate: str = "320k",
    total_samples: int | None = None,
) -> dict[str, Any]:
    """Encode master WAV to AAC (320k default) with closed-loop post-encode True-Peak verification.

    Guarantees the actual delivered AAC bitstream obeys ``true_peak_dbtp <= target_tp_dbtp``
    and integrated loudness within ``+/-0.5 LU`` of ``target_lufs`` (preventing lossy MDCT
    inter-sample overshoot spikes).
    """
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    trim_chain = (
        f"apad=whole_len={total_samples},atrim=end_sample={total_samples},asetpts=N/SR/TB"
        if total_samples
        else "asetpts=N/SR/TB"
    )

    correction_db = 0.0
    use_limiter = False
    limiter_db = target_tp_dbtp - 0.55
    eb: dict[str, float | None] = {}
    verified = False

    for attempt in range(1, 7):
        af_parts: list[str] = []
        if abs(correction_db) > 1e-4:
            af_parts.append(f"volume={correction_db:.4f}dB")
        if use_limiter:
            lim_lin = max(0.1, min(0.98, _db_to_lin(limiter_db)))
            af_parts.append(f"alimiter=limit={lim_lin:.5f}:attack=3:release=45:level=false:asc=true")
        af_parts.append(trim_chain)

        _run([
            ffmpeg_bin, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-i", str(master_wav),
            "-vn", "-af", ",".join(af_parts),
            "-c:a", "aac", "-b:a", str(bitrate), "-ar", str(SAMPLE_RATE), "-ac", "2",
            str(out_m4a),
        ])
        eb = measure_ebur128(ffmpeg_bin, out_m4a)
        cur_i = eb.get("integrated_lufs")
        cur_tp = eb.get("true_peak_dbtp")

        # Silent track passes directly
        if cur_i is None or cur_i <= -65.0:
            verified = True
            break

        tp_ok = cur_tp is None or cur_tp <= target_tp_dbtp - 0.04
        i_ok = abs(cur_i - target_lufs) <= 0.48
        if tp_ok and i_ok:
            verified = True
            break

        if not tp_ok and cur_tp is not None:
            over = cur_tp - (target_tp_dbtp - 0.25)
            # If simple transparent linear trim keeps I comfortably in spec, prefer linear trim
            if (cur_i - over) >= (target_lufs - 0.42) and not use_limiter:
                correction_db -= over
            else:
                # Engage transparent peak limiter + gently re-center integrated loudness
                use_limiter = True
                limiter_db -= max(0.30, over + 0.15)
                if cur_i < target_lufs - 0.35:
                    correction_db += (target_lufs - cur_i) * 0.6
        elif not i_ok:
            delta_i = target_lufs - cur_i
            if delta_i > 0 and cur_tp is not None and (cur_tp + delta_i) > (target_tp_dbtp - 0.20):
                use_limiter = True
            correction_db += delta_i

    return {
        "path": str(out_m4a),
        "bitrate": str(bitrate),
        "correction_db": round(correction_db, 3),
        "used_limiter": use_limiter,
        "attempts": attempt,
        "ebur128": eb,
        "verified": verified,
    }


def _resolve_clip_path(clip: dict[str, Any], base_dir: Path | None) -> Path:
    raw = clip.get("source_path") or clip.get("src")
    if not raw:
        raise ValueError(f"Clip missing 'src'/'source_path': {clip!r}")
    p = Path(raw)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p.resolve(strict=True)


def _resolve_optional_path(raw: str | Path, base_dir: Path | None) -> Path:
    p = Path(raw)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p.resolve(strict=True)


def mix_commercial_audio(
    clips: list[dict[str, Any]],
    post_cfg: dict[str, Any],
    out_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    *,
    hook_report=None,
) -> dict[str, Any]:
    """Mix 4-stem commercial audio (A1 Dialogue, A2 SFX, A3 RoomTone, A4 Music) + M&E + Master.

    Args:
        clips: Ordered list of timeline clip dicts (src/source_path, in, out, frames,
            optional timeline_in_frames, speed, gain, mute/mute_native_audio,
            j_cut_s, l_cut_s, id, subs).
        post_cfg: Post-production audio config dict (audio_profile, crossfade_ms,
            dialogue_cleanup, per_clip_leveling, room_tone, sfx, bgm, audio_vacuum,
            fps, total_frames, base_dir, ...).
        out_dir: Directory where A1..A4, me_mix.wav, and master_mix.wav are written.
        ffmpeg_bin: Path to ffmpeg executable.
        ffprobe_bin: Path to ffprobe executable.

    Returns:
        Structured dict containing stem/mix paths, per-clip raw vs leveled LUFS,
        collision-free audio_events (lanes -1..-4), and verified ebur128 stats.
    """
    if not clips:
        raise ValueError("clips must be a non-empty list")

    post_cfg = dict(post_cfg or {})
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(post_cfg["base_dir"]).resolve() if post_cfg.get("base_dir") else None

    fps = int(post_cfg.get("fps", DEFAULT_FPS))
    if fps <= 0:
        raise ValueError(f"Invalid fps: {fps}")

    profile_name = str(post_cfg.get("audio_profile", "commercial_web"))
    if profile_name not in AUDIO_PROFILES:
        raise ValueError(f"Unknown audio_profile {profile_name!r}; expected one of {sorted(AUDIO_PROFILES)}")
    prof = AUDIO_PROFILES[profile_name]
    target_lufs = float(post_cfg.get("target_lufs", prof["target_lufs"]))
    target_tp = float(post_cfg.get("target_tp_dbtp", prof["target_tp_dbtp"]))
    target_lra = float(post_cfg.get("target_lra", prof["target_lra"]))

    default_xf_ms = float(post_cfg.get("crossfade_ms", 28.0))
    if default_xf_ms < 0.0 or default_xf_ms > 500.0:
        raise ValueError(f"crossfade_ms out of range [0, 500]: {default_xf_ms}")

    per_clip_leveling = bool(post_cfg.get("per_clip_leveling", True))
    clip_target_offset = float(post_cfg.get("level_target_offset_lu", -1.5))
    max_boost_db = float(post_cfg.get("max_clip_boost_db", 20.0))
    max_ambient_boost_db = float(post_cfg.get("max_ambient_boost_db", 14.0))
    max_cut_db = float(post_cfg.get("max_clip_cut_db", 16.0))
    cleanup_filters = _dialogue_cleanup_filters(post_cfg)

    # 1. Normalize clip descriptors & compute timeline frame geometry
    probe_cache: dict[Path, dict[str, Any]] = {}
    norm_clips: list[dict[str, Any]] = []
    cursor_frames = 0
    for idx, raw_clip in enumerate(clips):
        src_path = _resolve_clip_path(raw_clip, base_dir)
        if src_path not in probe_cache:
            probe_cache[src_path] = probe_audio_info(ffprobe_bin, src_path)
        info = probe_cache[src_path]
        src_dur = float(raw_clip.get("source_duration_s") or info["duration_s"])

        in_s = float(raw_clip.get("in", raw_clip.get("in_s", 0.0)))
        out_s = float(raw_clip.get("out", raw_clip.get("out_s", src_dur)))
        if out_s <= in_s:
            raise ValueError(f"Clip {idx + 1} has invalid audio range [{in_s}, {out_s})")

        if "frames" in raw_clip and raw_clip["frames"] is not None:
            frames = int(raw_clip["frames"])
        else:
            frames = max(1, round((out_s - in_s) * fps))
        if frames <= 0:
            raise ValueError(f"Clip {idx + 1} frames must be positive")

        if "timeline_in_frames" in raw_clip and raw_clip["timeline_in_frames"] is not None:
            tl_in = int(raw_clip["timeline_in_frames"])
        else:
            tl_in = cursor_frames
        cursor_frames = max(cursor_frames, tl_in + frames)

        speed = float(raw_clip.get("speed") or ((out_s - in_s) * fps / frames))
        muted = bool(raw_clip.get("mute", False) or raw_clip.get("mute_native_audio", False))
        if not info["has_audio"]:
            muted = True
        j_cut_s = max(0.0, float(raw_clip.get("j_cut_s", 0.0)))
        l_cut_s = max(0.0, float(raw_clip.get("l_cut_s", 0.0)))
        user_gain_db = float(raw_clip.get("gain", 0.0))
        xf_ms = float(raw_clip.get("crossfade_ms", default_xf_ms))
        clip_id = str(raw_clip.get("id") or f"S{idx + 1:02d}_{src_path.stem}")

        norm_clips.append({
            "index": idx,
            "id": clip_id,
            "scene_id": str(raw_clip.get("scene_id") or "SC01"),
            "src_path": src_path,
            "src_dur": src_dur,
            "in_s": in_s,
            "out_s": out_s,
            "frames": frames,
            "tl_in_frames": tl_in,
            "tl_out_frames": tl_in + frames,
            "speed": speed,
            "muted": muted,
            "j_cut_s": j_cut_s,
            "l_cut_s": l_cut_s,
            "user_gain_db": user_gain_db,
            "xf_ms": xf_ms,
            "has_subs": bool(raw_clip.get("subs")),
            "has_dialogue": raw_clip.get("has_dialogue"),
            "pan": float(raw_clip.get("pan", 0.0) or 0.0),
            "reverb_preset": str(raw_clip.get("reverb_preset", "none") or "none"),
            "reverb_wet": float(raw_clip.get("reverb_wet", 0.0) or 0.0),
            "hdemucs": bool(raw_clip.get("hdemucs", False)),
            "dereverb": bool(raw_clip.get("dereverb", False)),
        })

    if hook_report is not None:
        import post_hooks
        post_hooks.set_leads(hook_report, norm_clips)

    total_frames = int(post_cfg.get("total_frames") or cursor_frames)
    total_samples = round(total_frames * SAMPLE_RATE / fps)
    if total_samples <= 0:
        raise ValueError("Timeline total_samples must be positive")

    # 2. Extract, measure raw LUFS, clean, level per clip, and assemble A1_dialogue
    a1_dialogue = np.zeros((total_samples, 2), dtype=np.float64)
    per_clip_lufs: list[dict[str, Any]] = []
    raw_clip_beds: list[np.ndarray] = []
    placed_dialogue_meta: list[dict[str, Any]] = []
    v2_audio_cfg = post_cfg.get("v2_audio") if isinstance(post_cfg.get("v2_audio"), dict) else None
    v2_audio_enabled = bool(v2_audio_cfg and v2_audio_cfg.get("enabled", True))
    v2_audio_mod = None
    v2_scene_targets: dict[str, dict[str, float]] = {}
    v2_clip_audio_reports: list[dict[str, Any]] = []
    v2_ambience_report: dict[str, Any] | None = None
    if v2_audio_enabled:
        import post_v2_audio as _v2_audio_mod
        v2_audio_mod = _v2_audio_mod
        # Lightweight scene vocal baseline pass for cross-shot dialogue spectral matching
        pre_metrics = []
        for idx_m, cm in enumerate(norm_clips):
            if cm["muted"]:
                pre_metrics.append({"index": idx_m, "scene_id": cm["scene_id"], "muted": True})
                continue
            seg_raw = _decode_audio_f64(ffmpeg_bin, cm["src_path"], start_s=cm["in_s"], end_s=cm["out_s"], speed=cm["speed"])
            pre_metrics.append({
                "index": idx_m,
                "scene_id": cm["scene_id"],
                "muted": False,
                "metrics_before": v2_audio_mod.analyze_dialogue_audio_metrics(seg_raw),
            })
        v2_scene_targets = v2_audio_mod.compute_scene_dialogue_eq_targets(pre_metrics)

    with TemporaryDirectory(prefix="flow-audio-") as tmp_str:
        tmp_dir = Path(tmp_str)
        n_clips = len(norm_clips)
        # First pass: probe/extract/repair/level each clip so outgoing crossfade tails know
        # whether the next clip had a leading Google Flow AAC priming zero-hole to bridge!
        prepared: list[dict[str, Any] | None] = [None] * n_clips

        for idx, c in enumerate(norm_clips):
            v_start_smp = round(c["tl_in_frames"] * SAMPLE_RATE / fps)
            v_end_smp = round(c["tl_out_frames"] * SAMPLE_RATE / fps)
            v_len_smp = max(1, v_end_smp - v_start_smp)

            if c["muted"]:
                per_clip_lufs.append({
                    "index": idx,
                    "id": c["id"],
                    "muted": True,
                    "raw_lufs": None,
                    "leveled_lufs": None,
                    "gain_applied_db": 0.0,
                    "j_cut_frames": 0,
                    "l_cut_frames": 0,
                })
                placed_dialogue_meta.append({
                    "index": idx,
                    "id": c["id"],
                    "muted": True,
                    "tl_start_smp": v_start_smp,
                    "tl_end_smp": v_end_smp,
                    "j_cut_frames": 0,
                    "l_cut_frames": 0,
                })
                continue

            has_prev = idx > 0 and not norm_clips[idx - 1]["muted"]
            has_next = idx + 1 < n_clips and not norm_clips[idx + 1]["muted"]
            half_xf_smp = round((c["xf_ms"] * 0.5) * SAMPLE_RATE / 1000.0)
            half_xf_smp = min(half_xf_smp, v_len_smp // 4)

            # Reserve up to 48 ms of extra post-handle when has_next so we can bridge any
            # leading AAC priming zero-hole on clip idx+1 seamlessly without re-decoding!
            priming_bridge_cap = min(round(0.048 * SAMPLE_RATE), v_len_smp // 3)
            req_pre_smp = round(c["j_cut_s"] * SAMPLE_RATE) if c["j_cut_s"] > 0 else (half_xf_smp if has_prev else 0)
            base_post_smp = round(c["l_cut_s"] * SAMPLE_RATE) if c["l_cut_s"] > 0 else (half_xf_smp if has_next else 0)
            fetch_post_smp = max(base_post_smp, priming_bridge_cap) if (has_next and c["l_cut_s"] == 0) else base_post_smp

            req_pre_smp = min(req_pre_smp, v_start_smp)
            base_post_smp = min(base_post_smp, max(0, total_samples - v_end_smp))
            fetch_post_smp = min(fetch_post_smp, max(0, total_samples - v_end_smp))

            speed = c["speed"]
            avail_pre_src = max(0.0, c["in_s"])
            avail_post_src = max(0.0, c["src_dur"] - c["out_s"])
            avail_pre_smp = round((avail_pre_src / speed) * SAMPLE_RATE)
            avail_post_smp = round((avail_post_src / speed) * SAMPLE_RATE)

            real_pre_smp = min(req_pre_smp, avail_pre_smp)
            real_post_smp = min(fetch_post_smp, avail_post_smp)

            shifted_j_smp = 0
            if c["j_cut_s"] > 0 and real_pre_smp < req_pre_smp and avail_pre_smp == 0:
                shifted_j_smp = req_pre_smp
                actual_pre_for_trim = 0
            else:
                actual_pre_for_trim = real_pre_smp

            trim_in_s = max(0.0, c["in_s"] - (actual_pre_for_trim / SAMPLE_RATE) * speed)
            trim_out_s = min(c["src_dur"], c["out_s"] + (real_post_smp / SAMPLE_RATE) * speed)

            raw_core = _decode_audio_f64(
                ffmpeg_bin, c["src_path"], start_s=c["in_s"], end_s=c["out_s"], speed=speed
            )
            if len(raw_core) > v_len_smp:
                raw_core = raw_core[:v_len_smp]
            raw_clip_beds.append(raw_core)
            raw_stats = _measure_array_loudness(
                ffmpeg_bin, raw_core, tmp_dir, f"raw_{idx}", target_lufs, target_tp, target_lra
            )
            raw_lufs = raw_stats.get("input_i")

            cleaned = _decode_audio_f64(
                ffmpeg_bin,
                c["src_path"],
                start_s=trim_in_s,
                end_s=trim_out_s,
                speed=speed,
                extra_filters=cleanup_filters,
            )
            expected_real_len = actual_pre_for_trim + v_len_smp + real_post_smp
            if len(cleaned) < expected_real_len:
                cleaned = np.pad(cleaned, ((0, expected_real_len - len(cleaned)), (0, 0)))
            elif len(cleaned) > expected_real_len:
                cleaned = cleaned[:expected_real_len]

            priming_info = {"lead_repaired_ms": 0.0, "tail_repaired_ms": 0.0}
            if post_cfg.get("repair_aac_priming", True) is not False:
                cleaned, priming_info = _repair_aac_priming_edges(cleaned)

            if v2_audio_mod is not None and v2_audio_cfg is not None:
                cleaned, v2_clip_rep = v2_audio_mod.enhance_clip_dialogue_v2(
                    cleaned,
                    clip_meta=c,
                    scene_vocal_target=v2_scene_targets.get(c["scene_id"]),
                    v2_audio_cfg=v2_audio_cfg,
                )
                v2_clip_audio_reports.append({"index": idx, "id": c["id"], "scene_id": c["scene_id"], **v2_clip_rep})

            core_clean = cleaned[actual_pre_for_trim:actual_pre_for_trim + v_len_smp]
            clean_stats = _measure_array_loudness(
                ffmpeg_bin, core_clean, tmp_dir, f"clean_{idx}", target_lufs, target_tp, target_lra
            )
            clean_lufs = clean_stats.get("input_i")

            gain_db = c["user_gain_db"]
            if per_clip_leveling and clean_lufs is not None and clean_lufs > -60.0:
                anchor = target_lufs + clip_target_offset
                is_ambient_quiet = (
                    clean_lufs <= -30.0
                    and not c["has_subs"]
                    and c["has_dialogue"] is not True
                )
                clip_goal = (anchor - 4.0) if is_ambient_quiet else anchor
                boost_cap = max_ambient_boost_db if is_ambient_quiet else max_boost_db
                artistic_trim = max(-4.0, min(4.0, c["user_gain_db"]))
                needed_db = (clip_goal + artistic_trim) - clean_lufs
                gain_db = max(-max_cut_db, min(boost_cap, needed_db))

            leveled = cleaned * _db_to_lin(gain_db)
            leveled = _soft_limit_f64(leveled, ceiling_dbfs=-1.5, knee_margin_db=1.8)

            leveled_core = leveled[actual_pre_for_trim:actual_pre_for_trim + v_len_smp]
            lev_stats = _measure_array_loudness(
                ffmpeg_bin, leveled_core, tmp_dir, f"lev_{idx}", target_lufs, target_tp, target_lra
            )
            leveled_lufs = lev_stats.get("input_i")

            actual_j_smp = (
                min(v_start_smp, shifted_j_smp) if shifted_j_smp > 0
                else (real_pre_smp if c["j_cut_s"] > 0 else 0)
            )
            actual_l_smp = min(base_post_smp, real_post_smp) if c["l_cut_s"] > 0 else 0
            j_frames = round(actual_j_smp * fps / SAMPLE_RATE) if c["j_cut_s"] > 0 else 0
            l_frames = round(actual_l_smp * fps / SAMPLE_RATE) if c["l_cut_s"] > 0 else 0

            per_clip_lufs.append({
                "index": idx,
                "id": c["id"],
                "muted": False,
                "raw_lufs": round(raw_lufs, 2) if raw_lufs is not None else None,
                "leveled_lufs": round(leveled_lufs, 2) if leveled_lufs is not None else None,
                "gain_applied_db": round(gain_db, 2),
                "j_cut_frames": j_frames,
                "l_cut_frames": l_frames,
                "priming_repaired_ms": priming_info,
            })
            prepared[idx] = {
                "clip": c,
                "leveled": leveled,
                "v_start_smp": v_start_smp,
                "v_end_smp": v_end_smp,
                "v_len_smp": v_len_smp,
                "has_prev": has_prev,
                "has_next": has_next,
                "half_xf_smp": half_xf_smp,
                "req_pre_smp": req_pre_smp,
                "base_post_smp": base_post_smp,
                "actual_pre_for_trim": actual_pre_for_trim,
                "real_pre_smp": real_pre_smp,
                "real_post_smp": real_post_smp,
                "shifted_j_smp": shifted_j_smp,
                "actual_j_smp": actual_j_smp,
                "actual_l_smp": actual_l_smp,
                "j_frames": j_frames,
                "l_frames": l_frames,
                "lead_repaired_smp": round(priming_info["lead_repaired_ms"] * SAMPLE_RATE / 1000.0),
            }
            placed_dialogue_meta.append({
                "index": idx,
                "id": c["id"],
                "muted": False,
                "tl_start_smp": v_start_smp,
                "tl_end_smp": v_end_smp,
                "j_cut_frames": j_frames,
                "l_cut_frames": l_frames,
            })

        # Second pass: place clips onto A1_dialogue with equal-power crossfades & priming bridge tails
        for idx in range(n_clips):
            p = prepared[idx]
            if p is None:
                continue
            c = p["clip"]
            leveled = p["leveled"]
            v_start_smp = p["v_start_smp"]
            v_end_smp = p["v_end_smp"]
            v_len_smp = p["v_len_smp"]
            has_prev = p["has_prev"]
            has_next = p["has_next"]
            half_xf_smp = p["half_xf_smp"]
            actual_pre = p["actual_pre_for_trim"]
            real_post = p["real_post_smp"]

            # If next clip had a leading AAC priming zero-hole and no explicit L-cut was set,
            # extend this outgoing clip's crossfade tail right across the priming pad!
            next_p = prepared[idx + 1] if (idx + 1 < n_clips) else None
            next_priming_smp = (
                min(next_p["lead_repaired_smp"], round(0.048 * SAMPLE_RATE), max(0, total_samples - v_end_smp))
                if (next_p is not None and c["l_cut_s"] == 0 and next_p["clip"]["j_cut_s"] == 0)
                else 0
            )
            desired_post_smp = max(p["base_post_smp"], next_priming_smp) if has_next else 0
            desired_post_smp = min(desired_post_smp, max(0, total_samples - v_end_smp))

            # Trim or extend leveled buffer to exact [actual_pre, v_len, desired_post]
            keep_post = min(real_post, desired_post_smp)
            leveled_used = leveled[:actual_pre + v_len_smp + keep_post]

            reflect_pre = (p["req_pre_smp"] - p["real_pre_smp"]) if (c["j_cut_s"] == 0 and has_prev and p["real_pre_smp"] < p["req_pre_smp"]) else 0
            reflect_post = (desired_post_smp - keep_post) if (c["l_cut_s"] == 0 and has_next and keep_post < desired_post_smp) else 0
            if reflect_pre > 0 or reflect_post > 0:
                leveled_used = _pad_edge_reflection(leveled_used, reflect_pre, reflect_post)

            total_pre_smp = actual_pre + reflect_pre
            if p["shifted_j_smp"] > 0:
                tl_start = max(0, v_start_smp - p["shifted_j_smp"])
            else:
                tl_start = max(0, v_start_smp - total_pre_smp)

            tl_end = min(total_samples, tl_start + len(leveled_used))
            place_len = tl_end - tl_start
            if place_len <= 0:
                continue
            seg = leveled_used[:place_len].copy()

            edge_fade = min(round(0.010 * SAMPLE_RATE), place_len // 4)
            if idx == 0 or not has_prev:
                in_fade = edge_fade
            elif c["j_cut_s"] > 0:
                in_fade = min(max(2 * half_xf_smp, min(p["actual_j_smp"], round(0.060 * SAMPLE_RATE))), place_len // 3)
            else:
                in_fade = min(2 * half_xf_smp, place_len // 3)

            if idx == n_clips - 1 or not has_next:
                out_fade = edge_fade
            elif c["l_cut_s"] > 0:
                out_fade = min(max(2 * half_xf_smp, min(p["actual_l_smp"], round(0.060 * SAMPLE_RATE))), place_len // 3)
            elif next_priming_smp > half_xf_smp:
                # Smooth equal-power fade-out spanning [cut - half_xf, cut + next_priming_smp]
                out_fade = min(half_xf_smp + next_priming_smp, place_len // 3)
            else:
                out_fade = min(2 * half_xf_smp, place_len // 3)

            if in_fade > 0:
                seg[:in_fade] *= _equal_power_fade_in(in_fade)
            if out_fade > 0:
                seg[-out_fade:] *= _equal_power_fade_out(out_fade)

            a1_dialogue[tl_start:tl_end] += seg
            placed_dialogue_meta[idx]["tl_start_smp"] = tl_start
            placed_dialogue_meta[idx]["tl_end_smp"] = tl_end

        # Compute active dialogue RMS reference (75th percentile of active speech blocks,
        # avoiding downward bias from inter-line silences) for Room Tone & BGM balancing.
        block = 480
        n_blk = max(1, total_samples // block)
        if n_blk * block > 0:
            blk_rms = np.sqrt(np.mean((a1_dialogue[:n_blk * block] ** 2).reshape(n_blk, block, 2), axis=(1, 2)))
            blk_db = np.where(blk_rms > 1e-12, 20.0 * np.log10(np.maximum(blk_rms, 1e-12)), -120.0)
            active_blk = blk_db[blk_db > -38.0]
            if active_blk.size == 0:
                active_blk = blk_db[blk_db > -48.0]
            dialogue_active_rms_db = float(np.percentile(active_blk, 75)) if active_blk.size > 0 else _rms_db(a1_dialogue)
        else:
            dialogue_active_rms_db = _rms_db(a1_dialogue)

        # 3. Build A2_sfx.wav (frame-locked SFX inserts)
        a2_sfx = np.zeros((total_samples, 2), dtype=np.float64)
        sfx_entries: list[dict[str, Any]] = []
        raw_sfx_list = post_cfg.get("sfx") or []
        for s_idx, item in enumerate(raw_sfx_list):
            if not isinstance(item, dict):
                raise ValueError(f"SFX entry {s_idx} must be a dict")
            sfx_path = _resolve_optional_path(item.get("path") or item.get("src"), base_dir)
            if "at_frame" in item and item["at_frame"] is not None:
                at_frame = int(item["at_frame"])
                at_smp = round(at_frame * SAMPLE_RATE / fps)
            else:
                at_s = float(item.get("at_s", 0.0))
                at_smp = round(at_s * SAMPLE_RATE)
                at_frame = round(at_s * fps)
            s_in = float(item.get("in_s", 0.0))
            s_out = item.get("out_s")
            if s_out is None and item.get("duration_s") is not None:
                s_out = s_in + float(item["duration_s"])
            s_data = _decode_audio_f64(
                ffmpeg_bin, sfx_path, start_s=s_in, end_s=float(s_out) if s_out is not None else None
            )
            if s_data.size == 0:
                continue
            s_gain = float(item.get("gain_db", 0.0))
            s_data *= _db_to_lin(s_gain)
            pan = max(-1.0, min(1.0, float(item.get("pan", 0.0))))
            if abs(pan) > 1e-6:
                angle = (pan + 1.0) * math.pi * 0.25
                s_data[:, 0] *= math.cos(angle) * math.sqrt(2.0)
                s_data[:, 1] *= math.sin(angle) * math.sqrt(2.0)

            fi_n = min(round(float(item.get("fade_in_ms", 8.0)) * SAMPLE_RATE / 1000.0), len(s_data) // 3)
            fo_n = min(round(float(item.get("fade_out_ms", 15.0)) * SAMPLE_RATE / 1000.0), len(s_data) // 3)
            if fi_n > 0:
                s_data[:fi_n] *= _cosine_ramp_in(fi_n)
            if fo_n > 0:
                s_data[-fo_n:] *= _cosine_ramp_out(fo_n)

            src_offset = max(0, -at_smp)
            dst_start = max(0, at_smp)
            copy_n = min(len(s_data) - src_offset, total_samples - dst_start)
            if copy_n > 0:
                a2_sfx[dst_start:dst_start + copy_n] += s_data[src_offset:src_offset + copy_n]
                dur_frames = max(1, round(copy_n * fps / SAMPLE_RATE))
                sfx_entries.append({
                    "name": str(item.get("name") or sfx_path.stem),
                    "source_path": str(sfx_path),
                    "timeline_in_frames": max(0, min(total_frames - 1, at_frame)),
                    "duration_frames": min(dur_frames, total_frames - max(0, min(total_frames - 1, at_frame))),
                    "gain_db": s_gain,
                })

        # 4. Build A3_roomtone.wav (user-supplied or auto-extracted quiet floor)
        room_cfg = post_cfg.get("room_tone", "auto")
        if room_cfg is False or (isinstance(room_cfg, dict) and room_cfg.get("enabled") is False):
            a3_roomtone = np.zeros((total_samples, 2), dtype=np.float64)
            room_report: dict[str, Any] = {"mode": "disabled"}
        elif room_cfg is None or room_cfg == "auto" or (isinstance(room_cfg, dict) and not (room_cfg.get("path") or room_cfg.get("src"))):
            under_db = float(room_cfg.get("under_dialogue_db", -24.0)) if isinstance(room_cfg, dict) else -24.0
            a3_roomtone, room_report = _extract_auto_roomtone(
                raw_clip_beds, total_samples, dialogue_active_rms_db, under_dialogue_db=under_db
            )
        else:
            if isinstance(room_cfg, (str, Path)):
                rt_path = _resolve_optional_path(room_cfg, base_dir)
                rt_level_db = None
                under_db = -24.0
            else:
                rt_path = _resolve_optional_path(room_cfg.get("path") or room_cfg.get("src"), base_dir)
                rt_level_db = room_cfg.get("level_db")
                under_db = float(room_cfg.get("under_dialogue_db", -24.0))
            rt_data = _decode_audio_f64(ffmpeg_bin, rt_path)
            target_rt_db = float(rt_level_db) if rt_level_db is not None else min(dialogue_active_rms_db + under_db, -30.0)
            cur_rms = math.sqrt(float(np.mean(rt_data * rt_data))) if rt_data.size else 0.0
            if cur_rms > 1e-12:
                rt_data = rt_data * (_db_to_lin(target_rt_db) / cur_rms)
            a3_roomtone = _seamless_loop(rt_data, total_samples, crossfade_ms=50.0)
            room_report = {
                "mode": "supplied",
                "path": str(rt_path),
                "target_rms_db": round(target_rt_db, 2),
                "measured_rms_db": round(_rms_db(a3_roomtone), 2),
            }

        if v2_audio_mod is not None and v2_audio_cfg is not None:
            scene_cuts = [
                norm_clips[i]["tl_in_frames"]
                for i in range(1, len(norm_clips))
                if norm_clips[i]["scene_id"] != norm_clips[i - 1]["scene_id"]
            ]
            a3_roomtone, v2_ambience_report = v2_audio_mod.smooth_ambience_seams(
                a3_roomtone, scene_cuts, fps=fps
            )

        # 5. Build A4_music.wav (BGM + 2.4 kHz -2.5 dB speech carve + 50 ms lookahead ducking + audio_vacuum)
        bgm_cfg = post_cfg.get("bgm")
        a4_music = np.zeros((total_samples, 2), dtype=np.float64)
        bgm_report: dict[str, Any] = {"enabled": False}
        if bgm_cfg:
            if isinstance(bgm_cfg, (str, Path)):
                bgm_dict: dict[str, Any] = {"path": str(bgm_cfg)}
            elif isinstance(bgm_cfg, dict):
                bgm_dict = dict(bgm_cfg)
            else:
                raise ValueError("post.bgm must be a path string or config object")

            bgm_path = _resolve_optional_path(bgm_dict.get("path") or bgm_dict.get("src"), base_dir)
            bgm_in = float(bgm_dict.get("in_s", 0.0))
            bgm_raw = _decode_audio_f64(ffmpeg_bin, bgm_path, start_s=bgm_in)
            if bgm_raw.size > 0:
                if bgm_dict.get("loop", True) and len(bgm_raw) < total_samples:
                    bgm_bed = _seamless_loop(bgm_raw, total_samples, crossfade_ms=80.0)
                else:
                    bgm_bed = np.zeros((total_samples, 2), dtype=np.float64)
                    n_copy = min(total_samples, len(bgm_raw))
                    bgm_bed[:n_copy] = bgm_raw[:n_copy]

                # Calibrate BGM base loudness cleanly beneath dialogue anchor
                base_lufs = float(bgm_dict.get("base_lufs", target_lufs - 10.0))
                bgm_meas = _measure_array_loudness(
                    ffmpeg_bin, bgm_bed, tmp_dir, "bgm_raw", target_lufs, target_tp, target_lra
                )
                bgm_in_i = bgm_meas.get("input_i")
                if bgm_dict.get("gain_db") is not None:
                    bgm_init_gain = float(bgm_dict["gain_db"])
                elif bgm_in_i is not None:
                    bgm_init_gain = base_lufs - bgm_in_i
                else:
                    bgm_init_gain = -12.0
                bgm_bed *= _db_to_lin(bgm_init_gain)

                # Speech-band carve (2.4 kHz -2.5 dB Q=1.2) so voice clarity cuts cleanly through music
                carve_hz = float(bgm_dict.get("speech_carve_hz", 2400.0))
                carve_db = float(bgm_dict.get("speech_carve_db", -2.5))
                carve_q = float(bgm_dict.get("speech_carve_q", 1.2))
                bgm_bed = _apply_peaking_eq(bgm_bed, carve_hz, carve_db, carve_q)

                # 50 ms-lookahead dialogue auto-ducking (-4..-7 dB, default -6.0 dB)
                duck_db = float(bgm_dict.get("duck_db", -6.0))
                lookahead_ms = float(bgm_dict.get("duck_lookahead_ms", 50.0))
                attack_ms = float(bgm_dict.get("duck_attack_ms", 25.0))
                release_ms = float(bgm_dict.get("duck_release_ms", 220.0))
                duck_env, duck_stats = _compute_lookahead_ducking(
                    a1_dialogue,
                    total_samples,
                    duck_db=duck_db,
                    lookahead_ms=lookahead_ms,
                    attack_ms=attack_ms,
                    release_ms=release_ms,
                )
                bgm_bed *= duck_env[:, None]

                # Musical fade-in / fade-out
                fi_s = max(0.0, float(bgm_dict.get("fade_in_s", 0.4)))
                fo_s = max(0.0, float(bgm_dict.get("fade_out_s", 0.9)))
                fi_n = min(round(fi_s * SAMPLE_RATE), total_samples // 3)
                fo_n = min(round(fo_s * SAMPLE_RATE), total_samples // 3)
                if fi_n > 0:
                    bgm_bed[:fi_n] *= _cosine_ramp_in(fi_n)
                if fo_n > 0:
                    bgm_bed[-fo_n:] *= _cosine_ramp_out(fo_n)

                a4_music = bgm_bed
                bgm_report = {
                    "enabled": True,
                    "path": str(bgm_path),
                    "raw_lufs": round(bgm_in_i, 2) if bgm_in_i is not None else None,
                    "base_lufs": base_lufs,
                    "initial_gain_db": round(bgm_init_gain, 2),
                    "speech_carve_hz": carve_hz,
                    "speech_carve_db": carve_db,
                    "speech_carve_q": carve_q,
                    "ducking": duck_stats,
                }

        # 6. Apply scripted audio_vacuum silence windows (default music; optionally roomtone/sfx)
        vacuum_windows = list(post_cfg.get("audio_vacuum") or [])
        if isinstance(bgm_cfg, dict) and bgm_cfg.get("audio_vacuum"):
            vacuum_windows.extend(bgm_cfg["audio_vacuum"])
        applied_vacuums: list[dict[str, Any]] = []
        if vacuum_windows:
            a4_music, v_mus = _apply_audio_vacuum(a4_music, vacuum_windows, total_samples, fps, "music")
            a3_roomtone, v_rt = _apply_audio_vacuum(a3_roomtone, vacuum_windows, total_samples, fps, "roomtone")
            a2_sfx, v_sfx = _apply_audio_vacuum(a2_sfx, vacuum_windows, total_samples, fps, "sfx")
            applied_vacuums = v_mus + v_rt + v_sfx

        # 7. Sum pre-master and run two-pass EBU R128 mastering + automatic ebur128 verify
        if hook_report is not None:
            post_hooks.apply_mix(hook_report, a3_roomtone, a4_music, SAMPLE_RATE, per_clip_lufs)
        pre_master = a1_dialogue + a2_sfx + a3_roomtone + a4_music
        master_path = out_dir / "master_mix.wav"
        aac_headroom_db = float(post_cfg.get("aac_headroom_db", 0.6))
        mastering = _master_two_pass_r128(
            ffmpeg_bin=ffmpeg_bin,
            pre_master=pre_master,
            out_master_wav=master_path,
            total_samples=total_samples,
            target_lufs=target_lufs,
            target_tp=target_tp,
            target_lra=target_lra,
            tmp_dir=tmp_dir,
            aac_headroom_db=aac_headroom_db,
        )

        # Loudness-align all 4 stems + me_mix using the verified master gain so
        # importing A1..A4 at 0 dB faders in DaVinci Resolve sums identically to master_mix!
        align_lin = _db_to_lin(mastering["applied_gain_db"]) if not mastering["silent"] else 1.0
        ceil_db = mastering["wav_tp_limit_dbtp"] - 0.15
        a1_out = _soft_limit_f64(a1_dialogue * align_lin, ceiling_dbfs=ceil_db)
        a2_out = _soft_limit_f64(a2_sfx * align_lin, ceiling_dbfs=ceil_db)
        a3_out = _soft_limit_f64(a3_roomtone * align_lin, ceiling_dbfs=ceil_db)
        a4_out = _soft_limit_f64(a4_music * align_lin, ceiling_dbfs=ceil_db)
        me_out = _soft_limit_f64((a2_sfx + a3_roomtone + a4_music) * align_lin, ceiling_dbfs=ceil_db)

        a1_path = _write_wav_24bit(ffmpeg_bin, out_dir / "A1_dialogue.wav", a1_out)
        a2_path = _write_wav_24bit(ffmpeg_bin, out_dir / "A2_sfx.wav", a2_out)
        a3_path = _write_wav_24bit(ffmpeg_bin, out_dir / "A3_roomtone.wav", a3_out)
        a4_path = _write_wav_24bit(ffmpeg_bin, out_dir / "A4_music.wav", a4_out)
        me_path = _write_wav_24bit(ffmpeg_bin, out_dir / "me_mix.wav", me_out)

    # 8. Build guaranteed collision-free audio_events across lanes -1..-4 for NLE round-trip
    audio_events: list[dict[str, Any]] = []

    # Lane -1 (Dialogue): split at non-overlapping J/L-adjusted audio edit points referencing A1_dialogue.wav
    # Guarantees zero same-lane overlap while preserving exact split-edit visibility in Resolve/FCPXML/OTIO!
    split_points = [0]
    for i in range(len(norm_clips) - 1):
        cut_f = norm_clips[i]["tl_out_frames"]
        l_f = placed_dialogue_meta[i]["l_cut_frames"]
        j_f = placed_dialogue_meta[i + 1]["j_cut_frames"]
        # Audio edit point shifts forward on L-cut, backward on J-cut
        shifted = cut_f + l_f - j_f
        lo = split_points[-1] + 1
        hi = max(lo, norm_clips[i + 1]["tl_out_frames"] - 1)
        if lo <= hi:
            split_points.append(max(lo, min(hi, shifted)))
        else:
            split_points.append(cut_f)
    split_points.append(total_frames)

    for i, c in enumerate(norm_clips):
        seg_in = split_points[i]
        seg_out = split_points[i + 1]
        if seg_out > seg_in:
            audio_events.append({
                "lane": -1,
                "role": "dialogue",
                "name": f"A1_{c['id']}",
                "path": str(a1_path),
                "timeline_in_frames": seg_in,
                "src_in_frames": seg_in,
                "duration_frames": seg_out - seg_in,
            })

    # Lane -2 (SFX): individual frame-locked inserts when non-overlapping, else full A2_sfx stem
    sfx_sorted = sorted(sfx_entries, key=lambda e: (e["timeline_in_frames"], e["duration_frames"]))
    sfx_overlaps = any(
        sfx_sorted[i]["timeline_in_frames"] + sfx_sorted[i]["duration_frames"] > sfx_sorted[i + 1]["timeline_in_frames"]
        for i in range(len(sfx_sorted) - 1)
    )
    if sfx_sorted and not sfx_overlaps:
        for e in sfx_sorted:
            audio_events.append({
                "lane": -2,
                "role": "effects",
                "name": f"A2_{e['name']}",
                "path": str(a2_path),
                "timeline_in_frames": e["timeline_in_frames"],
                "src_in_frames": e["timeline_in_frames"],
                "duration_frames": e["duration_frames"],
            })
    else:
        audio_events.append({
            "lane": -2,
            "role": "effects",
            "name": "A2_sfx",
            "path": str(a2_path),
            "timeline_in_frames": 0,
            "src_in_frames": 0,
            "duration_frames": total_frames,
        })

    # Lane -3 (Room Tone) & Lane -4 (Music): full continuous stems
    audio_events.append({
        "lane": -3,
        "role": "effects.roomtone",
        "name": "A3_roomtone",
        "path": str(a3_path),
        "timeline_in_frames": 0,
        "src_in_frames": 0,
        "duration_frames": total_frames,
    })
    audio_events.append({
        "lane": -4,
        "role": "music",
        "name": "A4_music",
        "path": str(a4_path),
        "timeline_in_frames": 0,
        "src_in_frames": 0,
        "duration_frames": total_frames,
    })

    # Verify final master_mix.wav format contract
    master_info = probe_audio_info(ffprobe_bin, master_path)
    if master_info["sample_rate"] != SAMPLE_RATE or master_info["channels"] != 2:
        raise RuntimeError(f"master_mix.wav format mismatch: {master_info}")

    raw_lufs_vals = [x["raw_lufs"] for x in per_clip_lufs if x["raw_lufs"] is not None]
    lev_lufs_vals = [x["leveled_lufs"] for x in per_clip_lufs if x["leveled_lufs"] is not None]

    return {
        "audio_profile": profile_name,
        "target_lufs": target_lufs,
        "target_tp_dbtp": target_tp,
        "target_lra": target_lra,
        "sample_rate": SAMPLE_RATE,
        "bit_depth": 24,
        "channels": 2,
        "fps": fps,
        "total_frames": total_frames,
        "total_samples": total_samples,
        "duration_s": round(total_samples / SAMPLE_RATE, 6),
        "crossfade_ms": default_xf_ms,
        "stems": {
            "A1_dialogue": str(a1_path),
            "A2_sfx": str(a2_path),
            "A3_roomtone": str(a3_path),
            "A4_music": str(a4_path),
        },
        "me_mix": str(me_path),
        "master_mix": str(master_path),
        "per_clip_lufs": per_clip_lufs,
        "swing_summary": {
            "raw_range_lu": round(max(raw_lufs_vals) - min(raw_lufs_vals), 2) if len(raw_lufs_vals) >= 2 else 0.0,
            "leveled_range_lu": round(max(lev_lufs_vals) - min(lev_lufs_vals), 2) if len(lev_lufs_vals) >= 2 else 0.0,
        },
        "room_tone": room_report,
        "bgm": bgm_report,
        "sfx_inserts": sfx_entries,
        "audio_vacuums": applied_vacuums,
        "mastering": mastering,
        "ebur128": mastering["ebur128"],
        "audio_events": audio_events,
        **(
            {
                "v2_audio": {
                    "enabled": True,
                    "samples_per_frame": SAMPLE_RATE // fps,
                    "total_samples": total_samples,
                    "exact_frame_sample_match": total_samples == total_frames * (SAMPLE_RATE // fps),
                    "scene_vocal_targets": v2_scene_targets,
                    "clips": v2_clip_audio_reports,
                    "ambience_seams": v2_ambience_report,
                }
            }
            if v2_audio_enabled
            else {}
        ),
    }


def main(argv: list[str] | None = None) -> int:
    from config_loader import load_config, resolve_binary

    parser = argparse.ArgumentParser(description="Run 4-stem Murch commercial audio post on a timeline JSON.")
    parser.add_argument("timeline", type=Path, help="Timeline JSON containing clips[] and optional post{}")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for WAV stems and mix")
    parser.add_argument("--profile", choices=tuple(AUDIO_PROFILES.keys()), default=None, help="Override audio_profile")
    args = parser.parse_args(argv)

    cfg = load_config()
    ff = str(resolve_binary(cfg["ffmpeg"], "ffmpeg"))
    fp = str(resolve_binary(cfg["ffprobe"], "ffprobe"))

    tl_path = args.timeline.resolve(strict=True)
    edl = json.loads(tl_path.read_text(encoding="utf-8-sig"))
    post = dict(edl.get("post") or {})
    post.setdefault("base_dir", str(tl_path.parent))
    if args.profile:
        post["audio_profile"] = args.profile
    if "total_frames" in edl:
        post.setdefault("total_frames", edl["total_frames"])

    report = mix_commercial_audio(edl["clips"], post, args.out_dir, ff, fp)
    report_path = args.out_dir.resolve() / "audio_post_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "master_mix": report["master_mix"],
        "ebur128": report["ebur128"],
        "swing_summary": report["swing_summary"],
        "verified": report["mastering"]["verified"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
