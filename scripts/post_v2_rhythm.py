"""P1.1 Rhythm analysis, beat/downbeat/section recommendations, and safe opt-in cut alignment.

Reuses local vibe-video-pipeline's `analyze_music.py` beat/downbeat/phrase algorithm
(phase-coherent 0.01 BPM comb refinement, 16-second drift verification, mod-4 downbeats,
and 24-band spectral novelty sections). Combines music beat grid with dialogue speech
windows and visual motion profiles to suggest cut adjustments, pause trims, J/L cuts,
and transitions. Default mode is strictly advisory (`"suggest"`); optional `"apply"`
mode only makes safe adjustments that protect dialogue, transition handles, and total_frames.
"""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks, stft

from post_v2_media import (
    FPS,
    decode_audio_pyav,
    feature_dict,
    probe_media_pyav,
    resolve_local_tool_paths,
)

PACING_PROFILES: dict[str, dict[str, Any]] = {
    "dialogue": {
        "max_snap_frames": 4,
        "prefer_downbeat": False,
        "default_j_cut_s": 0.25,
        "default_l_cut_s": 0.25,
        "scene_transition": "cut",
        "pause_trim_min_s": 0.35,
    },
    "action": {
        "max_snap_frames": 6,
        "prefer_downbeat": True,
        "default_j_cut_s": 0.125,
        "default_l_cut_s": 0.0,
        "scene_transition": "cut",
        "pause_trim_min_s": 0.20,
    },
    "emotion": {
        "max_snap_frames": 6,
        "prefer_downbeat": True,
        "default_j_cut_s": 0.375,
        "default_l_cut_s": 0.50,
        "scene_transition": "dissolve",
        "pause_trim_min_s": 0.55,
    },
    "commercial": {
        "max_snap_frames": 5,
        "prefer_downbeat": True,
        "default_j_cut_s": 0.20,
        "default_l_cut_s": 0.15,
        "scene_transition": "cut",
        "pause_trim_min_s": 0.25,
    },
}


def _load_vibe_analyze_music_module():
    """Dynamically load C:\\AI\\vibe-video-pipeline\\scripts\\analyze_music.py with isolated config_loader."""
    tools = resolve_local_tool_paths()
    script_path = tools["vibe_analyze_music"]
    if not script_path.is_file():
        return None
    import sys

    vibe_scripts = str(script_path.parent)
    saved_cfg_mod = sys.modules.pop("config_loader", None)
    sys.path.insert(0, vibe_scripts)
    try:
        spec = importlib.util.spec_from_file_location("vibe_analyze_music", str(script_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if vibe_scripts in sys.path:
            sys.path.remove(vibe_scripts)
        sys.modules.pop("config_loader", None)
        if saved_cfg_mod is not None:
            sys.modules["config_loader"] = saved_cfg_mod


def analyze_music_grid(
    audio_path: Path,
    *,
    bpm_min: float = 65.0,
    bpm_max: float = 175.0,
    refine_span: float = 6.0,
    refine_step: float = 0.02,
    trim_end: float | None = None,
) -> dict[str, Any]:
    """Extract BPM, phase, beat grid, mod-4 downbeats, and musical sections via vibe-video-pipeline."""
    audio_path = Path(audio_path).resolve(strict=True)
    x_full = decode_audio_pyav(audio_path, sample_rate=48000, channels=1).astype(np.float32)
    sr = 48000
    dur = len(x_full) / float(sr)
    if len(x_full) < sr or float(np.sqrt(np.mean(x_full ** 2))) < 1e-5:
        return {
            "source_file": audio_path.name,
            "reused_vibe_module": False,
            "duration_s": round(dur, 3),
            "bpm": None,
            "phase_s": 0.0,
            "bar_phase": 0,
            "beats_s": [],
            "downbeats_s": [],
            "sections_s": [],
            "reason": "too_short_or_silent",
        }

    vibe_mod = _load_vibe_analyze_music_module()
    if vibe_mod is not None and hasattr(vibe_mod, "analyze_audio") and dur >= 2.4:
        # Bridge _load_mono_pcm to PyAV so vibe-video-pipeline's exact algorithm runs without external ffmpeg
        orig_loader = getattr(vibe_mod, "_load_mono_pcm", None)
        try:
            vibe_mod._load_mono_pcm = lambda p, _ff: (x_full, sr)
            analysis, tempo, meta = vibe_mod.analyze_audio(
                audio_path=audio_path,
                ffmpeg=Path("ffmpeg"),
                bpm_min=bpm_min,
                bpm_max=bpm_max,
                refine_span=refine_span,
                refine_step=refine_step,
                trim_end=trim_end,
            )
            bpm = float(tempo["bpm"])
            phase = float(tempo["phase"])
            bar_phase = int(tempo["bar_phase"])
            per_s = 60.0 / max(bpm, 1.0)
            beats = []
            k = 0
            while True:
                t = phase + k * per_s
                if t > dur + 0.01:
                    break
                if t >= 0.0:
                    beats.append(round(t, 4))
                k += 1
            downbeats = [b for idx, b in enumerate(beats) if (idx % 4) == bar_phase]
            return {
                "source_file": audio_path.name,
                "reused_vibe_module": True,
                "vibe_module_path": str(resolve_local_tool_paths()["vibe_analyze_music"]),
                "duration_s": round(dur, 3),
                "bpm": round(bpm, 3),
                "phase_s": round(phase, 4),
                "bar_phase": bar_phase,
                "downbeat_hits": tempo.get("downbeat_hits"),
                "max_residual_drift_ms": tempo.get("max_residual_drift_ms"),
                "beats_s": beats,
                "downbeats_s": downbeats,
                "sections_s": [round(float(s[0]), 3) for s in (analysis.get("sections") or [])],
                "low_onsets_s": analysis.get("low_onsets") or [],
            }
        except (IndexError, ValueError):
            pass
        finally:
            if orig_loader is not None:
                vibe_mod._load_mono_pcm = orig_loader

    # Self-contained fallback implementing the same onset-flux + autocorrelation beat grid
    _f, s, flux_norm = _fallback_flux(x_full, sr, hop=512)
    fps_s = sr / 512.0
    flux_unit = flux_norm / (flux_norm.max() + 1e-9)
    ac = np.correlate(flux_unit, flux_unit, mode="full")[len(flux_unit) - 1:]
    lags = np.arange(len(ac)) / fps_s
    mask = (lags > 60.0 / bpm_max) & (lags < 60.0 / bpm_min)
    bpm = float(60.0 / lags[mask][int(np.argmax(ac[mask]))]) if np.any(mask) else 120.0
    per_s = 60.0 / bpm
    beats = [round(k * per_s, 4) for k in range(int(dur / per_s) + 1)]
    return {
        "source_file": audio_path.name,
        "reused_vibe_module": False,
        "duration_s": round(dur, 3),
        "bpm": round(bpm, 3),
        "phase_s": 0.0,
        "bar_phase": 0,
        "beats_s": beats,
        "downbeats_s": beats[::4],
        "sections_s": [],
    }


def _fallback_flux(x: np.ndarray, sr: int, hop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, _t, z = stft(x, sr, nperseg=2048, noverlap=2048 - hop)
    s = np.log1p(30.0 * np.abs(z))
    fps_s = sr / hop
    flux = np.r_[0.0, np.maximum(0.0, np.diff(s, axis=1)).sum(axis=0)]
    win = max(1, int(fps_s))
    flux_norm = (flux - np.convolve(flux, np.ones(win) / win, mode="same")).clip(0.0)
    return f, s, flux_norm


def _clip_speech_bounds_src(clip: dict[str, Any], caption_clip_report: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Return earliest and latest speech/subtitle timestamp in source seconds for a clip."""
    starts, ends = [], []
    for sub in (clip.get("subs") or []):
        starts.append(float(sub[0]))
        ends.append(float(sub[1]))
    if caption_clip_report:
        for row in (caption_clip_report.get("timeline_projection") or []):
            src_rng = row.get("source_s")
            if src_rng and len(src_rng) == 2:
                starts.append(float(src_rng[0]))
                ends.append(float(src_rng[1]))
    if not starts:
        return None, None
    return min(starts), max(ends)


def analyze_and_apply_rhythm(
    edl: dict[str, Any],
    v2_cfg: dict[str, Any],
    *,
    base_dir: Path,
    captions_report: dict[str, Any] | None = None,
    motion_by_clip: dict[str, dict[str, Any]] | None = None,
    protected_clips: set[int] | None = None,
) -> dict[str, Any]:
    """Generate beat/downbeat/phrase rhythm recommendations and optionally apply safe edits."""
    r_cfg = feature_dict(v2_cfg, "rhythm", default_mode="suggest")
    mode = str(r_cfg.get("mode", "suggest"))
    clips = edl.get("clips") or []

    if not r_cfg.get("enabled", True) or mode == "off":
        return {
            "enabled": False,
            "mode": "off",
            "applied": False,
            "skipped_reason": "disabled_by_config",
            "music_analysis": None,
            "suggestions": [],
            "applied_changes": [],
            "edl": edl,
        }

    pacing_name = str(r_cfg.get("pacing", r_cfg.get("style", "dialogue"))).lower()
    if pacing_name not in PACING_PROFILES:
        pacing_name = "dialogue"
    profile = PACING_PROFILES[pacing_name]
    max_snap_frames = int(r_cfg.get("max_snap_frames", profile["max_snap_frames"]))
    speech_margin_s = float(r_cfg.get("speech_margin_s", 0.15))
    min_clip_frames = int(r_cfg.get("min_clip_frames", 18))
    apply_jl = bool(r_cfg.get("apply_jl_cuts", False))

    # Locate music source: explicit rhythm.music_path -> post.bgm -> first non-muted clip audio
    music_path: Path | None = None
    music_role = "none"
    raw_music = r_cfg.get("music_path") or r_cfg.get("bgm")
    if not raw_music:
        bgm_cfg = (edl.get("post") or {}).get("bgm")
        if isinstance(bgm_cfg, str):
            raw_music = bgm_cfg
        elif isinstance(bgm_cfg, dict):
            raw_music = bgm_cfg.get("path") or bgm_cfg.get("src")
    if raw_music:
        p = Path(str(raw_music))
        p = p if p.is_absolute() else (base_dir / p)
        if p.is_file():
            music_path = p.resolve()
            music_role = "bgm"
    if music_path is None:
        for c in clips:
            if not (c.get("mute") or c.get("mute_native_audio")):
                p = Path(c["src"]).resolve()
                if p.is_file():
                    music_path = p
                    music_role = f"clip:{c.get('id')}"
                    break

    music_info = analyze_music_grid(music_path) if music_path is not None else None
    beats = list((music_info or {}).get("beats_s") or [])
    downbeats = list((music_info or {}).get("downbeats_s") or [])
    sections = list((music_info or {}).get("sections_s") or [])

    cap_by_idx = {int(r["index"]): r for r in ((captions_report or {}).get("clips") or [])}
    motion_map = motion_by_clip or {}

    # Compute current cut positions on editorial timeline
    cur_edl = deepcopy(edl)
    cur_clips = cur_edl["clips"]
    cut_positions: list[int] = []
    offset = 0
    for idx, c in enumerate(cur_clips):
        tr = c.get("transition_in")
        ov = 0
        if isinstance(tr, str) and tr in ("dissolve", "dip_to_black"):
            ov = 12
        elif isinstance(tr, dict) and tr.get("type") in ("dissolve", "dip_to_black"):
            ov = int(tr.get("frames") or 12)
        if idx > 0:
            cut_positions.append(offset - ov)
        offset = (offset - ov) + int(c["frames"])

    suggestions: list[dict[str, Any]] = []
    applied_changes: list[dict[str, Any]] = []
    orig_total_frames = int(edl["total_frames"])

    src_dur_cache: dict[str, float] = {}

    def _source_duration_s(clip_obj: dict[str, Any], fallback_s: float) -> float:
        if clip_obj.get("source_duration_s") is not None:
            return float(clip_obj["source_duration_s"])
        p_str = str(Path(clip_obj["src"]).resolve())
        if p_str not in src_dur_cache:
            try:
                src_dur_cache[p_str] = float(probe_media_pyav(Path(p_str))["duration_s"])
            except Exception:
                src_dur_cache[p_str] = fallback_s
        return max(fallback_s, src_dur_cache[p_str])

    for cut_i, cut_frame in enumerate(cut_positions):
        prev_c = cur_clips[cut_i]
        next_c = cur_clips[cut_i + 1]
        prev_id = str(prev_c.get("id") or f"S{cut_i + 1:02d}")
        next_id = str(next_c.get("id") or f"S{cut_i + 2:02d}")
        cut_s = cut_frame / float(FPS)

        prev_in = float(prev_c.get("in", 0.0) or 0.0)
        prev_out_raw = prev_c.get("out")
        prev_out = float(prev_out_raw) if prev_out_raw is not None else (prev_in + int(prev_c["frames"]) / FPS)
        prev_dur = _source_duration_s(prev_c, max(prev_out, prev_in + int(prev_c["frames"]) / FPS))
        next_in = float(next_c.get("in", 0.0) or 0.0)
        next_out_raw = next_c.get("out")
        next_out = float(next_out_raw) if next_out_raw is not None else (next_in + int(next_c["frames"]) / FPS)
        next_dur = _source_duration_s(next_c, max(next_out, next_in + int(next_c["frames"]) / FPS))

        prev_sp_s, prev_sp_e = _clip_speech_bounds_src(prev_c, cap_by_idx.get(cut_i))
        next_sp_s, next_sp_e = _clip_speech_bounds_src(next_c, cap_by_idx.get(cut_i + 1))

        # 1. Nearest beat / downbeat & section boundary
        # Prefer downbeat when within max_snap_frames; otherwise fall back to nearest beat.
        nearest_beat_s = min(beats, key=lambda b: abs(b - cut_s)) if beats else None
        nearest_db_s = min(downbeats, key=lambda b: abs(b - cut_s)) if downbeats else None
        if profile["prefer_downbeat"] and nearest_db_s is not None and abs(round((nearest_db_s - cut_s) * FPS)) <= max_snap_frames:
            anchor_s = nearest_db_s
        else:
            anchor_s = nearest_beat_s
        raw_delta_f = round((anchor_s - cut_s) * FPS) if anchor_s is not None else 0
        near_section = any(abs(sec - cut_s) <= 0.75 for sec in sections)

        # 2. Trailing/leading dead pause detection outside speech windows
        prev_tail_pause_s = round(max(0.0, prev_out - prev_sp_e), 4) if prev_sp_e is not None else None
        next_lead_pause_s = round(max(0.0, next_sp_s - next_in), 4) if next_sp_s is not None else None

        # 3. J-Cut / L-Cut recommendations grounded in true source handles
        avail_next_pre_s = max(0.0, next_in)
        avail_prev_post_s = max(0.0, prev_dur - prev_out)
        rec_j_cut_s = round(min(profile["default_j_cut_s"], avail_next_pre_s), 4) if (next_sp_s is not None and avail_next_pre_s >= 0.08) else 0.0
        rec_l_cut_s = round(min(profile["default_l_cut_s"], avail_prev_post_s), 4) if (prev_sp_e is not None and avail_prev_post_s >= 0.08) else 0.0

        # 4. Transition recommendation based on scene change, musical section, and motion
        same_scene = str(prev_c.get("scene_id") or "SC01") == str(next_c.get("scene_id") or "SC01")
        next_motion = (motion_map.get(next_id) or {}).get("motion_class", "unknown")
        if not same_scene and (near_section or pacing_name == "emotion"):
            rec_trans = {"type": "dissolve", "frames": 12} if pacing_name != "action" else {"type": "cut", "frames": 0}
        elif not same_scene and pacing_name == "commercial" and near_section:
            rec_trans = {"type": "dip_to_black", "frames": 8}
        else:
            rec_trans = {"type": "cut", "frames": 0}

        # Check safe applicability of shifting cut by raw_delta_f (preserving exact total_frames!)
        safe_shift = 0
        apply_skip_reason = None
        anchor_locked = bool(protected_clips and (cut_i in protected_clips or cut_i + 1 in protected_clips))
        if anchor_locked and raw_delta_f != 0:
            apply_skip_reason = "hook_anchor"
        elif raw_delta_f == 0:
            apply_skip_reason = "already_on_beat"
        elif abs(raw_delta_f) > max_snap_frames:
            apply_skip_reason = f"beat_delta_exceeds_cap ({raw_delta_f:+d}f > ±{max_snap_frames}f)"
        else:
            # Verify no xfade overlap violation, no speed/retime distortion, valid handles, and speech safety
            prev_speed = (prev_out - prev_in) * FPS / max(1, int(prev_c["frames"]))
            next_speed = (next_out - next_in) * FPS / max(1, int(next_c["frames"]))
            if abs(prev_speed - 1.0) > 0.02 or abs(next_speed - 1.0) > 0.02:
                apply_skip_reason = "retimed_clip_protected"
            else:
                new_prev_f = int(prev_c["frames"]) + raw_delta_f
                new_next_f = int(next_c["frames"]) - raw_delta_f
                new_prev_out = prev_out + raw_delta_f / float(FPS)
                new_next_in = next_in + raw_delta_f / float(FPS)

                # Transition handle margins
                tr_prev = prev_c.get("transition_in")
                tr_next = next_c.get("transition_in")
                ov_prev = tr_prev.get("frames", 12) if isinstance(tr_prev, dict) and tr_prev.get("type") in ("dissolve", "dip_to_black") else (12 if tr_prev in ("dissolve", "dip_to_black") else 0)
                ov_next = tr_next.get("frames", 12) if isinstance(tr_next, dict) and tr_next.get("type") in ("dissolve", "dip_to_black") else (12 if tr_next in ("dissolve", "dip_to_black") else 0)

                if new_prev_f < max(min_clip_frames, ov_prev + ov_next + 4) or new_next_f < max(min_clip_frames, ov_next + 4):
                    apply_skip_reason = "transition_or_min_duration_guard"
                elif new_prev_out > prev_dur + 1e-4 or new_prev_out <= prev_in + 0.1 or new_next_in < -1e-4 or new_next_in >= next_out - 0.1:
                    apply_skip_reason = "insufficient_source_handle"
                elif prev_sp_e is not None and new_prev_out < prev_sp_e + speech_margin_s:
                    apply_skip_reason = "speech_tail_protected"
                elif next_sp_s is not None and new_next_in > next_sp_s - speech_margin_s:
                    apply_skip_reason = "speech_onset_protected"
                else:
                    safe_shift = raw_delta_f

        row: dict[str, Any] = {
            "cut_index": cut_i + 1,
            "from_clip": prev_id,
            "to_clip": next_id,
            "cut_frame": cut_frame,
            "cut_s": round(cut_s, 4),
            "same_scene": same_scene,
            "next_motion_class": next_motion,
            "nearest_beat_s": nearest_beat_s,
            "nearest_downbeat_s": nearest_db_s,
            "near_musical_section": near_section,
            "recommended_shift_frames": raw_delta_f,
            "safe_shift_frames": safe_shift,
            "prev_tail_pause_s": prev_tail_pause_s,
            "next_lead_pause_s": next_lead_pause_s,
            "recommended_j_cut_s": rec_j_cut_s,
            "recommended_l_cut_s": rec_l_cut_s,
            "recommended_transition": rec_trans,
            "applied": False,
            "skipped_reason": apply_skip_reason if mode == "apply" else "suggest_only_mode",
        }

        if mode == "apply" and safe_shift != 0:
            prev_c["frames"] = int(prev_c["frames"]) + safe_shift
            prev_c["out"] = round(prev_out + safe_shift / float(FPS), 6)
            next_c["frames"] = int(next_c["frames"]) - safe_shift
            next_c["in"] = round(max(0.0, next_in + safe_shift / float(FPS)), 6)
            row["applied"] = True
            row["skipped_reason"] = None
            row["new_cut_frame"] = cut_frame + safe_shift
            applied_changes.append({
                "cut_index": cut_i + 1,
                "from_clip": prev_id,
                "to_clip": next_id,
                "shift_frames": safe_shift,
                "new_prev_frames": prev_c["frames"],
                "new_next_frames": next_c["frames"],
            })

        if mode == "apply" and apply_jl and not anchor_locked:
            if rec_j_cut_s > 0 and not next_c.get("j_cut_s"):
                next_c["j_cut_s"] = rec_j_cut_s
                row["j_cut_applied_s"] = rec_j_cut_s
            if rec_l_cut_s > 0 and not prev_c.get("l_cut_s"):
                prev_c["l_cut_s"] = rec_l_cut_s
                row["l_cut_applied_s"] = rec_l_cut_s

        suggestions.append(row)

    # Hard invariant: total_frames must remain strictly identical!
    if mode == "apply":
        recalc_total = 0
        for idx, c in enumerate(cur_clips):
            tr = c.get("transition_in")
            ov = 0
            if isinstance(tr, str) and tr in ("dissolve", "dip_to_black"):
                ov = 12
            elif isinstance(tr, dict) and tr.get("type") in ("dissolve", "dip_to_black"):
                ov = int(tr.get("frames") or 12)
            recalc_total += int(c["frames"]) - ov
        if recalc_total != orig_total_frames:
            # Safety rollback if total_frames ever drifted
            cur_edl = deepcopy(edl)
            applied_changes = []
            for s in suggestions:
                s["applied"] = False
                s["skipped_reason"] = "total_frames_invariant_rollback"

    return {
        "schema_version": "post_v2_rhythm.v1",
        "enabled": True,
        "mode": mode,
        "pacing": pacing_name,
        "music_source": music_role,
        "music_analysis": music_info,
        "applied": bool(applied_changes),
        "total_frames_preserved": int(cur_edl["total_frames"]) == orig_total_frames,
        "suggestions": suggestions,
        "applied_changes": applied_changes,
        "edl": cur_edl if mode == "apply" else edl,
    }
