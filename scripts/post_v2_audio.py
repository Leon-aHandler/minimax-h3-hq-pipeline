"""P1.4 Intelligent CPU audio post-production (48 kHz stereo float64, exact 2000 samples/frame).

Builds on post_audio.py's 4-stem Murch engine (A1_dialogue, A2_sfx, A3_roomtone, A4_music,
me_mix, master_mix) with:
  1. Conservative broadband spectral denoise (STFT noise floor + capped Wiener reduction)
  2. Split-band dynamic de-esser (5.5-9.5 kHz sibilance control)
  3. Cross-shot dialogue spectral consistency & clarity analysis (bounded scene vocal EQ match)
  4. Spatial reverb (deterministic stereo room IRs) & equal-power stereo pan + ambience bridging
  5. Optional local CPU HDemucs vocal separation (`C:\\AI\\VoiceQA-CPU\\openvoice\\hdemucs_high_trained.pt`)
     and conservative spectral dereverb — strictly preserving original audio and performance/music
  6. Raw vs candidate metrics and automatic per-clip rollback on degradation
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from post_v2_media import (
    FPS,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    feature_dict,
    resolve_local_tool_paths,
)

# Lazy singleton for CPU HDemucs model (loaded ONLY when explicitly enabled)
_HDEMUCS_MODEL = None
_HDEMUCS_CHECKED = False


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _db_to_lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _rms_db(audio: np.ndarray, floor_db: float = -120.0) -> float:
    if audio.size == 0:
        return floor_db
    ms = float(np.mean(audio.astype(np.float64) ** 2))
    return floor_db if ms <= 1e-12 else max(floor_db, 10.0 * math.log10(ms))


def _band_rms_db(mono: np.ndarray, lo_hz: float, hi_hz: float, sr: int = SAMPLE_RATE) -> float:
    if len(mono) < 256:
        return -120.0
    nyq = sr * 0.5
    lo = max(20.0, min(lo_hz, nyq - 100.0))
    hi = max(lo + 40.0, min(hi_hz, nyq - 20.0))
    sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    filt = signal.sosfilt(sos, mono)
    return _rms_db(filt)


def _peaking_eq(audio: np.ndarray, fc: float, gain_db: float, q: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    if audio.size == 0 or abs(gain_db) < 0.05:
        return audio
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return signal.sosfilt(sos, audio, axis=0)


def analyze_dialogue_audio_metrics(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Compute SNR, mud/body/presence/sibilance band energies, and speech clarity index."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2:
        mono = np.mean(arr, axis=1)
    else:
        mono = arr
    if len(mono) < 480:
        return {
            "rms_db": -120.0,
            "peak_dbfs": -120.0,
            "snr_db": 0.0,
            "mud_db": -120.0,
            "body_db": -120.0,
            "presence_db": -120.0,
            "sibilance_db": -120.0,
            "sibilance_ratio_db": 0.0,
            "clarity_index_db": 0.0,
        }

    rms_db = _rms_db(mono)
    peak_lin = float(np.max(np.abs(arr)))
    peak_dbfs = -120.0 if peak_lin <= 1e-12 else round(20.0 * math.log10(peak_lin), 2)

    # Frame-based SNR estimate (p85 active speech vs p15 quiet noise floor)
    blk = max(240, int(0.020 * sr))
    nb = len(mono) // blk
    if nb >= 4:
        b_rms = np.sqrt(np.mean(mono[: nb * blk].reshape(nb, blk) ** 2, axis=1))
        b_db = np.where(b_rms > 1e-10, 20.0 * np.log10(np.maximum(b_rms, 1e-10)), -120.0)
        sig_db = float(np.percentile(b_db, 85))
        noise_db = float(np.percentile(b_db, 15))
        snr_db = max(0.0, sig_db - noise_db)
    else:
        snr_db = 0.0

    mud_db = _band_rms_db(mono, 120.0, 300.0, sr)
    body_db = _band_rms_db(mono, 300.0, 1200.0, sr)
    presence_db = _band_rms_db(mono, 1500.0, 4500.0, sr)
    sibilance_db = _band_rms_db(mono, 5500.0, 9500.0, sr)

    clarity_index = presence_db - 0.5 * (mud_db + body_db)
    sib_ratio = sibilance_db - body_db

    return {
        "rms_db": round(rms_db, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "snr_db": round(snr_db, 2),
        "mud_db": round(mud_db, 2),
        "body_db": round(body_db, 2),
        "presence_db": round(presence_db, 2),
        "sibilance_db": round(sibilance_db, 2),
        "sibilance_ratio_db": round(sib_ratio, 2),
        "clarity_index_db": round(clarity_index, 2),
    }


def apply_conservative_denoise(
    audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    max_reduction_db: float = 8.0,
    noise_percentile: float = 15.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Conservative STFT Wiener spectral denoise capped at max_reduction_db (zero musical noise)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    n_samples = len(arr)
    if n_samples < 2048 or _rms_db(arr) <= -62.0:
        return arr, {"applied": False, "skipped_reason": "too_short_or_silent", "max_reduction_db": 0.0}

    max_red = _clamp(max_reduction_db, 1.0, 12.0)
    floor_gain = _db_to_lin(-max_red)
    nperseg = 1024
    noverlap = 768
    out = np.empty_like(arr)
    avg_attens: list[float] = []

    for ch in range(arr.shape[1]):
        _f, _t, z = signal.stft(arr[:, ch], fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
        mag2 = (np.abs(z) ** 2) + 1e-18
        # Estimate stationary noise PSD per bin from the quietest frames
        noise_psd = np.percentile(mag2, noise_percentile, axis=1, keepdims=True)
        # Mild Wiener gain with conservative floor so natural ambience & breath survive
        snr_post = mag2 / np.maximum(noise_psd, 1e-18)
        gain = np.maximum(floor_gain, 1.0 - 0.85 / np.maximum(snr_post, 1.0))
        # Temporal smoothing of gain across STFT frames prevents musical noise chirps
        if gain.shape[1] >= 3:
            kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)[None, :]
            gain = signal.convolve(gain, kernel, mode="same")
            gain = np.clip(gain, floor_gain, 1.0)
        z_clean = z * gain
        _, rec = signal.istft(z_clean, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
        if len(rec) >= n_samples:
            out[:, ch] = rec[:n_samples]
        else:
            out[:, ch] = np.pad(rec, (0, n_samples - len(rec)))
        avg_attens.append(float(np.mean(gain)))

    mean_gain = float(np.mean(avg_attens))
    return out, {
        "applied": mean_gain < 0.992,
        "skipped_reason": None if mean_gain < 0.992 else "clean_signal_no_denoise_needed",
        "mean_gain_db": round(20.0 * math.log10(max(mean_gain, 1e-6)), 2),
        "max_reduction_db": round(max_red, 2),
    }


def apply_split_band_deesser(
    audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    lo_hz: float = 5500.0,
    hi_hz: float = 9500.0,
    max_reduction_db: float = 5.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dynamic split-band de-esser attenuating only excessive 5.5-9.5 kHz sibilance bursts."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if len(arr) < 1024 or _rms_db(arr) <= -55.0:
        return arr, {"applied": False, "skipped_reason": "too_short_or_silent", "max_attenuation_db": 0.0}

    sos = signal.butter(4, [lo_hz, hi_hz], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfilt(sos, arr, axis=0)
    body_sos = signal.butter(2, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    body = signal.sosfilt(body_sos, arr, axis=0)

    # 10 ms RMS envelope for sibilance vs body ratio
    blk = max(64, int(0.010 * sr))
    n_blk = math.ceil(len(arr) / blk)
    pad = n_blk * blk - len(arr)
    sib_sq = np.mean(sib * sib, axis=1)
    body_sq = np.mean(body * body, axis=1)
    if pad > 0:
        sib_sq = np.pad(sib_sq, (0, pad))
        body_sq = np.pad(body_sq, (0, pad))
    sib_env = np.sqrt(sib_sq.reshape(n_blk, blk).mean(axis=1))
    body_env = np.sqrt(body_sq.reshape(n_blk, blk).mean(axis=1))

    sib_db = np.where(sib_env > 1e-10, 20.0 * np.log10(np.maximum(sib_env, 1e-10)), -120.0)
    body_db = np.where(body_env > 1e-10, 20.0 * np.log10(np.maximum(body_env, 1e-10)), -120.0)

    # Trigger only when sibilance is both audible (> -36 dBFS) and hot relative to speech body (> body - 10 dB)
    excess = np.maximum(0.0, sib_db - np.maximum(-36.0, body_db - 10.0))
    red_db = np.minimum(_clamp(max_reduction_db, 1.0, 7.0), excess * 0.55)

    # Smooth attack/release envelope
    smooth = np.empty_like(red_db)
    cur = 0.0
    for i, target in enumerate(red_db):
        alpha = 0.25 if target > cur else 0.72
        cur = alpha * cur + (1.0 - alpha) * float(target)
        smooth[i] = cur

    peak_red = float(np.max(smooth)) if len(smooth) else 0.0
    if peak_red < 0.35:
        return arr, {"applied": False, "skipped_reason": "sibilance_within_safe_bounds", "max_attenuation_db": 0.0}

    env_db = np.interp(np.arange(len(arr), dtype=np.float64), np.arange(n_blk, dtype=np.float64) * blk, smooth)
    band_gain = np.power(10.0, -env_db / 20.0)[:, None]
    out = arr - sib * (1.0 - band_gain)
    return out, {
        "applied": True,
        "skipped_reason": None,
        "max_attenuation_db": round(-peak_red, 2),
        "mean_attenuation_db": round(-float(np.mean(env_db)), 3),
    }


def apply_conservative_dereverb(
    audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    strength: float = 0.25,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Conservative STFT late-reflection tail suppression (never hollows speech body)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    n_samples = len(arr)
    alpha = _clamp(strength, 0.0, 0.35)
    if n_samples < 4096 or alpha <= 0.02 or _rms_db(arr) <= -58.0:
        return arr, {"applied": False, "skipped_reason": "disabled_or_too_short", "strength": 0.0}

    nperseg = 1024
    noverlap = 768
    out = np.empty_like(arr)
    for ch in range(arr.shape[1]):
        _f, _t, z = signal.stft(arr[:, ch], fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
        pow_spec = np.abs(z) ** 2 + 1e-18
        # Estimate late reverb tail as exponentially decaying past energy delayed by 4 frames (~21 ms)
        late = np.zeros_like(pow_spec)
        decay = 0.72
        for ti in range(4, pow_spec.shape[1]):
            late[:, ti] = decay * late[:, ti - 1] + (1.0 - decay) * pow_spec[:, ti - 4]
        gain = np.clip(1.0 - alpha * (late / pow_spec), 0.55, 1.0)
        _, rec = signal.istft(z * gain, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
        out[:, ch] = rec[:n_samples] if len(rec) >= n_samples else np.pad(rec, (0, n_samples - len(rec)))
    return out, {"applied": True, "skipped_reason": None, "strength": round(alpha, 3)}


def _load_hdemucs_cpu():
    global _HDEMUCS_MODEL, _HDEMUCS_CHECKED
    if _HDEMUCS_CHECKED:
        return _HDEMUCS_MODEL
    _HDEMUCS_CHECKED = True
    weights = resolve_local_tool_paths()["hdemucs_weights"]
    if not weights.is_file():
        return None
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import torch
        import torchaudio

        torch.set_num_threads(2)
        model = torchaudio.models.hdemucs_high(sources=["drums", "bass", "other", "vocals"])
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        _HDEMUCS_MODEL = model
    except Exception:
        _HDEMUCS_MODEL = None
    return _HDEMUCS_MODEL


def apply_cpu_hdemucs_separation(
    audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    residual_attenuation_db: float = -4.0,
    vocal_boost_db: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optional offline CPU HDemucs vocal separation with conservative non-destructive remixing.

    Uses local weights at `C:\\AI\\VoiceQA-CPU\\openvoice\\hdemucs_high_trained.pt`.
    Never deletes performance or drops accompaniment to dead silence unless explicitly requested.
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    n_samples = len(arr)
    if n_samples < int(0.4 * sr) or _rms_db(arr) <= -58.0:
        return arr, {"applied": False, "skipped_reason": "too_short_or_silent"}

    model = _load_hdemucs_cpu()
    if model is None:
        return arr, {"applied": False, "skipped_reason": "hdemucs_weights_or_torchaudio_unavailable"}

    import torch

    # Resample 48 kHz -> 44.1 kHz (HDemucs training rate: ratio 147/160)
    up, down = 147, 160
    arr_44k = signal.resample_poly(arr, up, down, axis=0).astype(np.float32)
    n44 = len(arr_44k)

    # Chunked overlap-add inference (max 6s chunks to keep CPU RAM tight)
    chunk_len = 44100 * 6
    overlap = 44100 // 2
    vocals_44k = np.zeros_like(arr_44k)
    weight_44k = np.zeros((n44, 1), dtype=np.float32)

    with torch.no_grad():
        pos = 0
        while pos < n44:
            end = min(n44, pos + chunk_len)
            seg = arr_44k[pos:end]
            pad_n = max(0, 44100 - len(seg))
            if pad_n > 0:
                seg_in = np.pad(seg, ((0, pad_n), (0, 0)))
            else:
                seg_in = seg
            ref = seg_in.mean(axis=1)
            mean_r = float(ref.mean())
            std_r = float(ref.std()) + 1e-6
            normed = (seg_in - mean_r) / std_r
            ten = torch.from_numpy(normed.T).unsqueeze(0)  # (1, 2, T)
            sources = model(ten)[0]  # (4, 2, T): drums, bass, other, vocals
            voc = sources[3].numpy().T[: len(seg)] * std_r + mean_r
            w_win = np.ones((len(seg), 1), dtype=np.float32)
            if pos > 0:
                fade = min(overlap, len(seg) // 2)
                w_win[:fade, 0] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if end < n44:
                fade = min(overlap, len(seg) // 2)
                w_win[-fade:, 0] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            vocals_44k[pos:end] += voc * w_win
            weight_44k[pos:end] += w_win
            if end >= n44:
                break
            pos = end - overlap

    vocals_44k /= np.maximum(weight_44k, 1e-6)
    vocals_48k = signal.resample_poly(vocals_44k, down, up, axis=0).astype(np.float64)
    if len(vocals_48k) >= n_samples:
        vocals_48k = vocals_48k[:n_samples]
    else:
        vocals_48k = np.pad(vocals_48k, ((0, n_samples - len(vocals_48k)), (0, 0)))

    residual_48k = arr - vocals_48k
    orig_energy = float(np.mean(arr ** 2)) + 1e-12
    vocal_ratio = float(np.mean(vocals_48k ** 2)) / orig_energy

    # Leakage safety: if HDemucs captured < 8% of signal energy, audio is non-vocal ambience/SFX -> skip!
    if vocal_ratio < 0.08:
        return arr, {
            "applied": False,
            "skipped_reason": "low_vocal_energy_preserve_original",
            "vocal_energy_ratio": round(vocal_ratio, 4),
        }

    res_gain = _db_to_lin(_clamp(residual_attenuation_db, -9.0, 0.0))
    voc_gain = _db_to_lin(_clamp(vocal_boost_db, -3.0, 3.0))
    remixed = vocals_48k * voc_gain + residual_48k * res_gain
    return remixed, {
        "applied": True,
        "skipped_reason": None,
        "model": "HDEMUCS_HIGH_MUSDB_PLUS_CPU",
        "vocal_energy_ratio": round(vocal_ratio, 4),
        "residual_attenuation_db": round(_clamp(residual_attenuation_db, -9.0, 0.0), 2),
        "vocal_boost_db": round(_clamp(vocal_boost_db, -3.0, 3.0), 2),
    }


def apply_spatial_pan_and_reverb(
    audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    pan: float = 0.0,
    reverb_preset: str = "none",
    wet_mix: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply equal-power stereo panning and subtle deterministic room impulse reverb."""
    arr = np.asarray(audio, dtype=np.float64).copy()
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    n_samples = len(arr)
    pan_v = _clamp(pan, -1.0, 1.0)
    wet = _clamp(wet_mix, 0.0, 0.28)
    preset = str(reverb_preset or "none").lower()

    applied_pan = False
    if abs(pan_v) > 1e-3:
        angle = (pan_v + 1.0) * math.pi * 0.25
        arr[:, 0] *= math.cos(angle) * math.sqrt(2.0)
        arr[:, 1] *= math.sin(angle) * math.sqrt(2.0)
        applied_pan = True

    applied_rev = False
    room_specs = {
        "car_interior": (0.14, 2400.0, 11),
        "small_room": (0.28, 3800.0, 23),
        "hall": (0.65, 4500.0, 37),
        "exterior_slap": (0.18, 3200.0, 53),
    }
    if preset in room_specs and wet > 1e-3 and n_samples >= 256:
        rt60, damp_hz, seed = room_specs[preset]
        ir_len = max(256, min(int(rt60 * sr), sr))
        rng = np.random.default_rng(20261222 + seed)
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        decay = np.exp(-6.91 * t / max(rt60, 0.05))
        ir = rng.standard_normal((ir_len, 2)) * decay[:, None]
        # Suppress direct impulse overlap at 0..8 ms (pre-delay) so speech stays crisp
        predelay = min(ir_len // 3, int(0.008 * sr))
        ir[:predelay] = 0.0
        sos = signal.butter(2, [180.0, damp_hz], btype="bandpass", fs=sr, output="sos")
        ir = signal.sosfilt(sos, ir, axis=0)
        norm = math.sqrt(float(np.sum(ir[:, 0] ** 2))) + 1e-12
        ir /= norm
        wet_sig = np.column_stack([
            signal.fftconvolve(arr[:, 0], ir[:, 0], mode="full")[:n_samples],
            signal.fftconvolve(arr[:, 1], ir[:, 1], mode="full")[:n_samples],
        ])
        arr = arr * (1.0 - wet * 0.35) + wet_sig * wet
        applied_rev = True

    return arr, {
        "applied": applied_pan or applied_rev,
        "pan": round(pan_v, 3),
        "reverb_preset": preset if applied_rev else "none",
        "reverb_wet_mix": round(wet, 3) if applied_rev else 0.0,
    }


def compute_scene_dialogue_eq_targets(clip_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute per-scene median vocal mud/presence targets for cross-shot dialogue matching."""
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in clip_metrics:
        if row.get("muted") or row.get("metrics_before", {}).get("rms_db", -120.0) <= -52.0:
            continue
        by_scene.setdefault(str(row.get("scene_id") or "SC01"), []).append(row["metrics_before"])

    targets: dict[str, dict[str, float]] = {}
    for scene_id, rows in by_scene.items():
        targets[scene_id] = {
            "mud_minus_body": round(float(np.median([r["mud_db"] - r["body_db"] for r in rows])), 3),
            "presence_minus_body": round(float(np.median([r["presence_db"] - r["body_db"] for r in rows])), 3),
        }
    return targets


def enhance_clip_dialogue_v2(
    audio: np.ndarray,
    *,
    clip_meta: dict[str, Any],
    scene_vocal_target: dict[str, float] | None,
    v2_audio_cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply P1.4 intelligent dialogue cleanup, consistency EQ, spatial control, and safety rollback.

    Guarantees exact sample count preservation (2000 samples/frame @ 24 fps, 48 kHz stereo).
    """
    raw = np.asarray(audio, dtype=np.float64)
    if raw.ndim == 1:
        raw = np.column_stack([raw, raw])
    orig_len = len(raw)

    if not v2_audio_cfg.get("enabled", True):
        return raw, {"applied": False, "skipped_reason": "disabled_by_config", "rolled_back": False}

    before = analyze_dialogue_audio_metrics(raw)
    if orig_len < 480 or before["rms_db"] <= -60.0:
        return raw, {
            "applied": False,
            "skipped_reason": "silent_or_too_short",
            "rolled_back": False,
            "metrics_before": before,
            "metrics_after": before,
        }

    cand = raw.copy()
    stages: list[str] = []
    stage_details: dict[str, Any] = {}

    # 1. Optional CPU HDemucs vocal separation (explicit opt-in only)
    if bool(v2_audio_cfg.get("hdemucs", False)) or bool(clip_meta.get("hdemucs", False)):
        cand, hd_info = apply_cpu_hdemucs_separation(
            cand,
            residual_attenuation_db=float(v2_audio_cfg.get("hdemucs_residual_db", -4.0)),
            vocal_boost_db=float(v2_audio_cfg.get("hdemucs_vocal_boost_db", 0.0)),
        )
        stage_details["hdemucs"] = hd_info
        if hd_info.get("applied"):
            stages.append("hdemucs")

    # 2. Conservative spectral denoise
    if v2_audio_cfg.get("denoise", True) is not False:
        cand, dn_info = apply_conservative_denoise(
            cand,
            max_reduction_db=float(v2_audio_cfg.get("max_denoise_db", 7.5)),
        )
        stage_details["denoise"] = dn_info
        if dn_info.get("applied"):
            stages.append("denoise")

    # 3. Optional conservative dereverb
    if bool(v2_audio_cfg.get("dereverb", False)) or bool(clip_meta.get("dereverb", False)):
        cand, dr_info = apply_conservative_dereverb(
            cand,
            strength=float(v2_audio_cfg.get("dereverb_strength", 0.25)),
        )
        stage_details["dereverb"] = dr_info
        if dr_info.get("applied"):
            stages.append("dereverb")

    # 4. Split-band de-esser
    if v2_audio_cfg.get("deess", True) is not False:
        cand, de_info = apply_split_band_deesser(
            cand,
            max_reduction_db=float(v2_audio_cfg.get("max_deess_db", 5.0)),
        )
        stage_details["deess"] = de_info
        if de_info.get("applied"):
            stages.append("deess")

    # 5. Cross-shot dialogue spectral consistency EQ toward scene vocal median
    if v2_audio_cfg.get("dialogue_consistency", True) is not False and scene_vocal_target:
        cur_m = analyze_dialogue_audio_metrics(cand)
        cur_mud = cur_m["mud_db"] - cur_m["body_db"]
        cur_pres = cur_m["presence_db"] - cur_m["body_db"]
        mud_trim = _clamp((scene_vocal_target["mud_minus_body"] - cur_mud) * 0.45, -2.5, 2.0)
        pres_trim = _clamp((scene_vocal_target["presence_minus_body"] - cur_pres) * 0.45, -2.0, 2.5)
        eq_applied = False
        if abs(mud_trim) >= 0.4:
            cand = _peaking_eq(cand, 220.0, mud_trim, 1.1)
            eq_applied = True
        if abs(pres_trim) >= 0.4:
            cand = _peaking_eq(cand, 2800.0, pres_trim, 1.2)
            eq_applied = True
        stage_details["consistency_eq"] = {
            "applied": eq_applied,
            "mud_trim_db": round(mud_trim, 2),
            "presence_trim_db": round(pres_trim, 2),
        }
        if eq_applied:
            stages.append("consistency_eq")

    # 6. Spatial pan & room reverb control (per-clip or global config)
    pan_val = float(clip_meta.get("pan", v2_audio_cfg.get("pan", 0.0)) or 0.0)
    rev_preset = str(clip_meta.get("reverb_preset", v2_audio_cfg.get("reverb_preset", "none")) or "none")
    rev_wet = float(clip_meta.get("reverb_wet", v2_audio_cfg.get("reverb_wet", 0.0)) or 0.0)
    if abs(pan_val) > 1e-3 or (rev_preset != "none" and rev_wet > 1e-3):
        cand, sp_info = apply_spatial_pan_and_reverb(cand, pan=pan_val, reverb_preset=rev_preset, wet_mix=rev_wet)
        stage_details["spatial"] = sp_info
        if sp_info.get("applied"):
            stages.append("spatial")

    # Enforce exact sample count match
    if len(cand) > orig_len:
        cand = cand[:orig_len]
    elif len(cand) < orig_len:
        cand = np.pad(cand, ((0, orig_len - len(cand)), (0, 0)))

    # Soft peak safety guard
    peak = float(np.max(np.abs(cand)))
    if peak > 0.96:
        cand *= 0.96 / peak

    after = analyze_dialogue_audio_metrics(cand)

    # Safety rollback gate: never allow severe loudness collapse, clipping, or SNR collapse
    rollback_reasons: list[str] = []
    if after["rms_db"] < before["rms_db"] - 6.0:
        rollback_reasons.append(f"rms_collapsed ({before['rms_db']:.1f} -> {after['rms_db']:.1f} dBFS)")
    if after["peak_dbfs"] > -0.1:
        rollback_reasons.append(f"digital_clipping_risk ({after['peak_dbfs']:.2f} dBFS)")
    if before["snr_db"] >= 8.0 and after["snr_db"] < before["snr_db"] - 2.5:
        rollback_reasons.append(f"snr_degraded ({before['snr_db']:.1f} -> {after['snr_db']:.1f} dB)")

    if rollback_reasons:
        return raw, {
            "applied": False,
            "rolled_back": True,
            "rollback_reasons": rollback_reasons,
            "stages_attempted": stages,
            "stage_details": stage_details,
            "metrics_before": before,
            "metrics_after": before,
            "candidate_metrics": after,
            "samples": orig_len,
        }

    return cand, {
        "applied": bool(stages),
        "skipped_reason": None if stages else "no_audio_adjustments_needed",
        "rolled_back": False,
        "rollback_reasons": [],
        "stages_applied": stages,
        "stage_details": stage_details,
        "metrics_before": before,
        "metrics_after": after,
        "samples": orig_len,
    }


def smooth_ambience_seams(
    roomtone: np.ndarray,
    scene_cut_frames: list[int],
    *,
    fps: int = FPS,
    seam_ms: float = 120.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply subtle equal-power ambience dip/blend across scene changes so room floors bridge smoothly."""
    arr = np.asarray(roomtone, dtype=np.float64).copy()
    if arr.size == 0 or not scene_cut_frames:
        return arr, {"applied": False, "seams_smoothed": 0}
    half = max(32, round((seam_ms * 0.5) * SAMPLE_RATE / 1000.0))
    smoothed = 0
    for f in scene_cut_frames:
        center = round(int(f) * SAMPLE_RATE / fps)
        a = max(0, center - half)
        b = min(len(arr), center + half)
        span = b - a
        if span < 16:
            continue
        # Gentle 1.5 dB cosine breath across scene transition avoids abrupt noise floor step
        t = np.linspace(0.0, math.pi, span, dtype=np.float64)
        env = 1.0 - 0.16 * np.sin(t)
        arr[a:b] *= env[:, None]
        smoothed += 1
    return arr, {"applied": smoothed > 0, "seams_smoothed": smoothed, "seam_ms": seam_ms}
