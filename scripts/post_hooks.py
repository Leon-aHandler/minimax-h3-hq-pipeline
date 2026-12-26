"""Apply a retrieved hook plan to the real edit. Keep its citations out of edit IR and NLE exports."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from post_edit import FPS, XFADE_TRANSITION_MAP, _parse_transition_in, _resolve_slate_frames


def _positions(clips, title_frames):
    cursor = title_frames
    for i, clip in enumerate(clips):
        tr = _parse_transition_in(clip.get("transition_in"), i)
        if tr["type"] in XFADE_TRANSITION_MAP:
            cursor -= tr["frames"]
        yield cursor / FPS
        cursor += clip["frames"]


def _locked_track(post, stem):
    key = "bgm" if stem == "music" else "room_tone"
    track = post.get(key, None if key == "bgm" else "auto")
    if track is False or (key == "bgm" and not track):
        return "no_music_track" if key == "bgm" else "room_tone_disabled"
    if isinstance(track, dict):
        if track.get("enabled") is False or track.get("hooks") is False:
            return "track_disabled"
        # Gain staging is retained. User automation always wins over automatic envelopes.
        if track.get("audio_vacuum") or track.get("automation"):
            return "explicit_automation"
    for win in post.get("audio_vacuum") or []:
        affect = win.get("affect") or ["music"]
        if stem in affect or "all" in affect:
            return "explicit_automation"
    return None


def _lead(row, edl):
    """Only borrow real handles, never shift speech, interpolate a handle or replace an edit."""
    idx = row["clip_index"]
    if idx == 0:
        return "no_previous_clip"
    prev, cur = edl["clips"][idx - 1:idx + 1]
    if "j_cut_s" in cur or "l_cut_s" in prev or _parse_transition_in(cur.get("transition_in"), idx)["type"] != "cut":
        return "existing_transition"
    if edl.get("subs") or any(c.get("subs") or c.get("has_dialogue") is not False for c in (prev, cur)):
        return "speech_or_unknown_handle"
    if any(isinstance(c.get("hooks"), dict) and (
            c["hooks"].get("audio") is False or c["hooks"].get("audio_allowed") is False
    ) for c in (prev, cur)):
        return "audio_disabled"
    if any(c.get("mute") or c.get("mute_native_audio") or not c["origin"].get("sample_rate")
           or c.get("hooks") is False or c.get("knowledge") is False for c in (prev, cur)):
        return "no_safe_audio"
    source_start = float(cur.get("in", 0))
    speed = (float(cur.get("out", source_start + cur["frames"] / FPS)) - source_start) * FPS / cur["frames"]
    if abs(speed - 1) > 0.001 or row["start"] > 1 / FPS:
        return "retime_or_late_cue"
    frames = min(6, int((row["end"] - row["start"]) * FPS + 1e-6), int(source_start * FPS + 1e-6),
                 prev["frames"] // 3)
    if frames < 2:
        return "insufficient_handle"
    row.update(lead_frames=frames, timeline_start_s=row["clip_offset_s"] - frames / FPS,
               timeline_end_s=row["clip_offset_s"])
    return None


def prepare(edl, v2_cfg=None):
    """Plan once after conforming source ranges, before slates, reframe or rhythm edits."""
    if (edl.get("knowledge") is False or edl.get("hooks") is False
            or not edl.get("clips") or any("frames" not in c for c in edl["clips"])):
        return None
    from drama_hooks import plan_post
    from post_v2_media import feature_dict, feature_enabled

    plan = plan_post(edl)
    if not plan or (not plan.get("enabled") and not plan.get("checks")):
        return None
    clips = edl["clips"]
    post = edl.get("post") or {}
    titles = _resolve_slate_frames(post.get("title_card"), "post.title_card")
    offsets = list(_positions(clips, titles))
    audio_on = v2_cfg is None or feature_enabled(v2_cfg, "audio")
    rhythm = feature_dict(v2_cfg or {}, "rhythm")
    can_protect = rhythm.get("enabled", True) and rhythm.get("mode") == "apply"
    results = []
    # Avoid cumulative attenuation, even across overlapping clips.
    busy_until = {}
    for cue in plan["cues"]:
        idx, kind = cue["clip_index"], cue["kind"]
        if type(idx) is not int or not 0 <= idx < len(clips):
            raise ValueError("Hook clip index outside timeline")
        clip = clips[idx]
        start, end = float(cue["start"]), float(cue["end"])
        if not (0 <= start < end <= clip["frames"] / FPS + 0.001):
            raise ValueError(f"{clip['id']}: hook times outside trimmed clip")
        row = dict(cue, clip_id=clip["id"], clip_offset_s=offsets[idx],
                   timeline_start_s=offsets[idx] + start,
                   timeline_end_s=offsets[idx] + min(end, clip["frames"] / FPS))
        reason = None
        config = clip.get("hooks", True)
        audio_denied = any(isinstance(setting, dict) and (
            setting.get("audio") is False or setting.get("audio_allowed") is False
        ) for setting in (edl.get("hooks"), config))
        if config is False or clip.get("knowledge") is False:
            reason = "disabled_clip"
        elif kind == "hold":
            if not can_protect or len(clips) < 2:
                reason = "no_automatic_retiming"
        elif not audio_on or audio_denied:
            reason = "audio_disabled"
        elif kind == "lead":
            reason = _lead(row, edl)
        elif kind in ("focus", "dip", "return"):
            stem = "roomtone" if kind == "focus" else "music"
            row["stem"] = "A3_roomtone" if kind == "focus" else "A4_music"
            reason = _locked_track(post, stem)
            if not -9 <= float(cue["db"]) < 0:
                reason = "unsafe_gain"
            if end - start < 0.08:
                reason = "too_short"
            if not reason and row["timeline_start_s"] < busy_until.get(stem, 0):
                reason = "density_guard"
            if not reason:
                busy_until[stem] = row["timeline_end_s"] + 0.25
        else:
            reason = "unsupported_cue"
        row.update(status="skipped" if reason else "planned", reason=reason)
        results.append(row)
    return dict(deepcopy(plan), results=results, title_frames=titles, fps=FPS)


def media_edl(edl):
    """Do not forward private retrieval settings or shot notes to the conformer or NLE."""
    def clean(obj):
        return {k: v for k, v in obj.items() if k not in ("knowledge", "knowledge_review", "hooks")}
    out = clean(edl)
    out["clips"] = [clean(c) for c in edl["clips"]]
    return out


def preview(report):
    if report is not None:
        print(json.dumps({"drama_hooks": report}, ensure_ascii=False, allow_nan=False))


def protected(report):
    """Keep the anchor frames of timed cues intact when the rhythm module snaps cuts."""
    return {r["clip_index"] for r in (report or {}).get("results", []) if r["status"] == "planned"}


def mark_holds(report, rhythm):
    for row in (report or {}).get("results", []):
        if row["kind"] == "hold" and row["status"] == "planned":
            idx = row["clip_index"]
            protected_cuts = [r["cut_index"] for r in rhythm.get("suggestions", [])
                              if r["cut_index"] in (idx, idx + 1) and r["skipped_reason"] == "hook_anchor"]
            if protected_cuts:
                row.update(status="applied", reason="preserved_cut", protected_cuts=protected_cuts)
            else:
                row.update(status="skipped", reason="no_cut_needed_protection")


def set_leads(report, norm_clips):
    """After V2 ASR and exact handle probing, set J cuts on the internal mix descriptors only."""
    for row in report["results"]:
        if row["status"] != "planned" or row["kind"] != "lead":
            continue
        i = row["clip_index"] + int(report["title_frames"] > 0)
        prev, cur = norm_clips[i - 1:i + 1]
        duration = row["lead_frames"] / FPS
        if (any(c["has_subs"] or c["muted"] or c["has_dialogue"] is not False for c in (prev, cur))
                or prev["l_cut_s"] or cur["j_cut_s"] or duration * cur["speed"] > cur["in_s"] + 1e-6):
            row.update(status="skipped", reason="final_audio_guard")
        else:
            cur["j_cut_s"] = duration


def apply_mix(report, roomtone, music, sample_rate, lufs):
    """Only touch separate beds, in place, before loudness mastering. A1 and A2 are never passed in."""
    import numpy as np

    for row in report["results"]:
        if row["status"] != "planned":
            continue
        if row["kind"] == "lead":
            i = row["clip_index"] + int(report["title_frames"] > 0)
            if row["lead_frames"] == lufs[i]["j_cut_frames"]:
                row.update(status="applied", reason="verified_j_cut")
            else:
                row.update(status="skipped", reason="no_handle")
            continue
        if "stem" not in row:
            continue
        stem = roomtone if row["stem"] == "A3_roomtone" else music
        start = round(row["timeline_start_s"] * sample_rate)
        end = round(row["timeline_end_s"] * sample_rate)
        if not 0 <= start < end <= len(stem):
            raise ValueError("Hook envelope outside output")
        y = stem[start:end]
        power = float(np.mean(y * y))
        if power <= 1e-12:
            row.update(status="skipped", reason="silent_bed")
            continue
        # Ease up slowly after the reveal. Never raise the original gain or leave a step at a cut.
        n = min(round(0.05 * sample_rate), len(y) // 3)
        release = len(y) - n if row["kind"] == "return" else min(len(y) // 2, 3 * n)
        envelope = np.ones(len(y))
        envelope[:n] = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, n))
        envelope[-release:] = 0.5 + 0.5 * np.cos(np.linspace(0, math.pi, release))
        y *= np.power(10.0, envelope[:, None] * float(row["db"]) / 20)
        diff = 10 * math.log10(float(np.mean(y * y)) / power)
        row.update(status="applied", reason="bed_envelope", start_sample=start, end_sample=end,
                   measured_db=round(diff, 4))


def save(report, directory: Path):
    if report is None:
        return
    for row in report["results"]:
        if row["status"] == "planned":
            row.update(status="skipped", reason="not_rendered")
    count = sum(r["status"] == "applied" for r in report["results"])
    report.update(applied_count=count, skipped_count=len(report["results"]) - count)
    path = directory / "QC" / "drama-hooks.json"
    with path.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
