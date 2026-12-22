"""NLE round-trip exporter and structural validator for H3, Flow and mixed timelines.

Consumes canonical `edit_ir.json` (`schema_version: "flow_edit_ir.v1"`) and emits:
  - FCPXML 1.10 (`<stem>.fcpxml`) for DaVinci Resolve / Premiere Pro / Final Cut Pro
  - OpenTimelineIO (`<stem>.otio`) native JSON for DaVinci Resolve Free & Studio
  - CMX 3600 EDL (`<stem>.edl`) non-drop 24fps SMPTE timecode cut list
  - JianYing / CapCut desktop draft (`jianying_draft/draft_content.json` + `draft_meta_info.json`)
  - DaVinci Resolve Finish Pack (`resolve_pack/` with `.fcpxml`, `.otio`, `.edl`, `.cdl`, `.cube`, `.srt`, `stems/`, `IMPORT_GUIDE.md`)

Zero third-party pip dependencies: stdlib XML/JSON/urllib + optional ffprobe via config_loader.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
from urllib.parse import unquote, urlparse
import uuid
import xml.etree.ElementTree as ET

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_binary

CFG = load_config()
FFPROBE = resolve_binary(CFG["ffprobe"], "ffprobe")

ALL_FORMATS = ("fcpxml", "otio", "edl", "jianying", "resolve_pack")
CANONICAL_ROLE_LANES = {
    "dialogue": -1,
    "effects": -2,
    "sfx": -2,
    "effects.roomtone": -3,
    "roomtone": -3,
    "music": -4,
}
ROLE_TRACK_NAMES = {
    "dialogue": "A1_Dialogue",
    "effects": "A2_SFX",
    "sfx": "A2_SFX",
    "effects.roomtone": "A3_RoomTone",
    "roomtone": "A3_RoomTone",
    "music": "A4_Music",
}
UUID_NS = uuid.UUID("6d4f8c2e-5b11-4f88-9a3e-0f1b2c3d4e5f")


def _det_uuid(seed: str) -> str:
    return str(uuid.uuid5(UUID_NS, seed)).upper()


def _safe_stem(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "flow_timeline").strip())
    cleaned = cleaned.rstrip(". ")
    return cleaned or "flow_timeline"


def _resolve_ir_path(raw: str | Path | None, base_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw))
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    else:
        p = p.resolve()
    return p


def path_to_file_uri(path: Path) -> str:
    """RFC-8089/3986 percent-encoded file URI (handles Windows drive letters & CJK paths)."""
    return path.resolve().as_uri()


def file_uri_to_path(uri: str) -> Path:
    """Inverse of path_to_file_uri for both Windows (`file:///C:/...`) and POSIX."""
    parsed = urlparse(uri)
    if parsed.scheme.lower() != "file":
        raise ValueError(f"Expected file:// URI, got {uri!r}")
    raw_path = unquote(parsed.path)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        # UNC path on Windows: file://server/share/...
        raw_path = f"//{parsed.netloc}{raw_path}"
    elif os.name == "nt" and re.match(r"^/[A-Za-z]:", raw_path):
        raw_path = raw_path[1:]
    return Path(raw_path)


def fcpxml_frame_duration(fps: int) -> str:
    return f"100/{fps * 100}s"


def frames_to_fcpxml_time(frames: int, fps: int = 24) -> str:
    if frames == 0:
        return "0s"
    return f"{frames * 100}/{fps * 100}s"


def parse_fcpxml_time(text: str) -> Fraction:
    if not isinstance(text, str) or not text.endswith("s"):
        raise ValueError(f"Invalid FCPXML rational time: {text!r}")
    body = text[:-1]
    if "/" in body:
        num, den = body.split("/", 1)
        return Fraction(int(num), int(den))
    return Fraction(int(body), 1)


def is_frame_aligned(value: Fraction, fps: int) -> bool:
    frame_dur = Fraction(1, fps)
    ratio = value / frame_dur
    return ratio.denominator == 1


def frames_to_smpte(frames: int, fps: int = 24, tc_offset_hours: int = 0) -> str:
    total = max(0, int(frames)) + tc_offset_hours * 3600 * fps
    rem, f = divmod(total, fps)
    rem, s = divmod(rem, 60)
    h, m = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"


def smpte_to_frames(tc: str, fps: int = 24) -> int:
    parts = [int(x) for x in tc.strip().split(":")]
    if len(parts) != 4:
        raise ValueError(f"Invalid SMPTE timecode: {tc!r}")
    h, m, s, f = parts
    return ((h * 3600 + m * 60 + s) * fps) + f


def frames_to_us(frames: int, fps: int = 24) -> int:
    return round(frames * 1_000_000 / fps)


def seconds_to_srt_tc(sec: float) -> str:
    ms = max(0, round(sec * 1000))
    sec_i, rem_ms = divmod(ms, 1000)
    min_i, s = divmod(sec_i, 60)
    h, m = divmod(min_i, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{rem_ms:03d}"


def _probe_media_meta(path: Path, fps: int, cache: dict[Path, dict[str, Any]]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in cache:
        return cache[resolved]
    meta: dict[str, Any] = {
        "duration_frames": 0,
        "has_video": False,
        "has_audio": False,
        "audio_channels": 2,
        "audio_rate": 48000,
        "width": 0,
        "height": 0,
    }
    if resolved.is_file() and FFPROBE.is_file():
        try:
            out = subprocess.check_output(
                [
                    str(FFPROBE), "-v", "error", "-of", "json",
                    "-show_entries",
                    "stream=codec_type,width,height,duration,channels,sample_rate:format=duration",
                    str(resolved),
                ],
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            data = json.loads(out.decode("utf-8", "replace"))
            streams = data.get("streams") or []
            v = next((s for s in streams if s.get("codec_type") == "video"), None)
            a = next((s for s in streams if s.get("codec_type") == "audio"), None)
            dur_s = float((data.get("format") or {}).get("duration") or 0.0)
            if v:
                meta["has_video"] = True
                meta["width"] = int(v.get("width") or 0)
                meta["height"] = int(v.get("height") or 0)
                if v.get("duration"):
                    dur_s = max(dur_s, float(v["duration"]))
            if a:
                meta["has_audio"] = True
                meta["audio_channels"] = int(a.get("channels") or 2)
                meta["audio_rate"] = int(a.get("sample_rate") or 48000)
                if a.get("duration"):
                    dur_s = max(dur_s, float(a["duration"]))
            if dur_s > 0:
                meta["duration_frames"] = max(1, math.ceil(dur_s * fps))
        except Exception:
            pass
    cache[resolved] = meta
    return meta


def _normalize_role(role: str | None, lane: int | None) -> str:
    if role:
        low = role.strip().lower()
        if low in ("sfx", "foley"):
            return "effects"
        if low in ("roomtone", "room_tone", "ambient", "ambience"):
            return "effects.roomtone"
        return low
    if lane == -1:
        return "dialogue"
    if lane == -2:
        return "effects"
    if lane == -3:
        return "effects.roomtone"
    if lane == -4:
        return "music"
    return "effects"


def _collect_audio_events(edit_ir: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    """Return normalized audio events with guaranteed collision-free negative lanes."""
    total_frames = int(edit_ir["total_frames"])
    raw_events = list(edit_ir.get("audio_events") or [])
    normalized: list[dict[str, Any]] = []

    if raw_events:
        for idx, ev in enumerate(raw_events):
            p = _resolve_ir_path(ev.get("path"), base_dir)
            if p is None:
                continue
            tl_in = max(0, int(ev.get("timeline_in_frames", 0)))
            src_in = max(0, int(ev.get("src_in_frames", 0)))
            dur = int(ev.get("duration_frames", 0))
            if dur <= 0:
                continue
            # Clamp end to timeline boundary so tracks stay within [0, total_frames]
            if tl_in >= total_frames:
                continue
            dur = min(dur, total_frames - tl_in)
            role = _normalize_role(ev.get("role"), ev.get("lane"))
            base_lane = int(ev.get("lane") or CANONICAL_ROLE_LANES.get(role, -2))
            if base_lane >= 0:
                base_lane = CANONICAL_ROLE_LANES.get(role, -2)
            normalized.append({
                "index": idx,
                "name": str(ev.get("name") or p.stem),
                "role": role,
                "base_lane": base_lane,
                "path": p,
                "timeline_in_frames": tl_in,
                "src_in_frames": src_in,
                "duration_frames": dur,
            })
    else:
        # Fallback: synthesize continuous full-timeline events from outputs.stems or master_wav
        outputs = edit_ir.get("outputs") or {}
        stems = outputs.get("stems") or {}
        stem_spec = [
            ("A1_dialogue", -1, "dialogue"),
            ("A2_sfx", -2, "effects"),
            ("A3_roomtone", -3, "effects.roomtone"),
            ("A4_music", -4, "music"),
        ]
        for key, lane, role in stem_spec:
            p = _resolve_ir_path(stems.get(key), base_dir)
            if p is not None and p.is_file():
                normalized.append({
                    "index": len(normalized),
                    "name": key,
                    "role": role,
                    "base_lane": lane,
                    "path": p,
                    "timeline_in_frames": 0,
                    "src_in_frames": 0,
                    "duration_frames": total_frames,
                })
        if not normalized:
            master_wav = _resolve_ir_path(outputs.get("master_wav"), base_dir)
            if master_wav is not None and master_wav.is_file():
                normalized.append({
                    "index": 0,
                    "name": "master_mix",
                    "role": "dialogue",
                    "base_lane": -1,
                    "path": master_wav,
                    "timeline_in_frames": 0,
                    "src_in_frames": 0,
                    "duration_frames": total_frames,
                })

    # Assign collision-free negative lanes preserving role semantics.
    normalized.sort(key=lambda e: (abs(e["base_lane"]), e["timeline_in_frames"], e["duration_frames"], e["index"]))
    lane_intervals: dict[int, list[tuple[int, int]]] = {}
    used_lanes: set[int] = {-1, -2, -3, -4}

    def overlaps(lane_id: int, start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in lane_intervals.get(lane_id, []))

    for ev in normalized:
        start = ev["timeline_in_frames"]
        end = start + ev["duration_frames"]
        chosen = ev["base_lane"]
        if overlaps(chosen, start, end):
            cand = -5
            while overlaps(cand, start, end):
                cand -= 1
            chosen = cand
            used_lanes.add(chosen)
        lane_intervals.setdefault(chosen, []).append((start, end))
        ev["lane"] = chosen

    return normalized


def _format_transition(tr: Any) -> str:
    if isinstance(tr, dict):
        t = str(tr.get("type") or "cut")
        f = int(tr.get("frames") or 0)
        return f"{t}({f}f)" if (t != "cut" and f > 0) else t
    return str(tr or "cut")


def _collect_clips(edit_ir: dict[str, Any], base_dir: Path) -> list[dict[str, Any]]:
    raw_clips = list(edit_ir.get("clips") or [])
    if not raw_clips:
        raise ValueError("edit_ir.json must contain a non-empty 'clips' list")
    clips: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_clips):
        # Prefer conformed_path if it exists on disk, else source_path
        conformed = _resolve_ir_path(c.get("conformed_path"), base_dir)
        source = _resolve_ir_path(c.get("source_path"), base_dir)
        media = conformed if (conformed and conformed.is_file()) else (source or conformed)
        if media is None:
            raise ValueError(f"Clip {idx} missing both source_path and conformed_path")
        tl_in = int(c.get("timeline_in_frames", 0))
        tl_dur = int(c.get("timeline_duration_frames", 0))
        src_in = max(0, int(c.get("src_in_frames", 0)))
        src_out = int(c.get("src_out_frames", src_in + tl_dur))
        if tl_dur <= 0:
            raise ValueError(f"Clip {idx} has non-positive timeline_duration_frames={tl_dur}")
        clips.append({
            "index": int(c.get("index", idx)),
            "id": str(c.get("id") or f"S{idx + 1:02d}"),
            "scene_id": str(c.get("scene_id") or "SC01"),
            "media_path": media,
            "source_path": source or media,
            "conformed_path": conformed,
            "src_in_frames": src_in,
            "src_out_frames": max(src_in + 1, src_out),
            "timeline_in_frames": tl_in,
            "timeline_duration_frames": tl_dur,
            "speed": float(c.get("speed", 1.0) or 1.0),
            "transition_in": _format_transition(c.get("transition_in")),
            "j_cut_frames": int(c.get("j_cut_frames", 0) or 0),
            "l_cut_frames": int(c.get("l_cut_frames", 0) or 0),
            "cdl": c.get("cdl"),
        })
    clips.sort(key=lambda x: (x["timeline_in_frames"], x["index"]))
    return clips


def _collect_markers(edit_ir: dict[str, Any], clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total_frames = int(edit_ir["total_frames"])
    markers: list[dict[str, Any]] = []
    for m in edit_ir.get("markers") or []:
        f = max(0, min(total_frames - 1, int(m.get("frame", 0))))
        markers.append({
            "frame": f,
            "name": str(m.get("name") or f"Marker@{f}"),
            "note": str(m.get("note") or ""),
        })
    # Add automatic scene-boundary markers if user didn't supply any
    if not markers:
        prev_scene = None
        for c in clips:
            if c["scene_id"] != prev_scene:
                markers.append({
                    "frame": max(0, min(total_frames - 1, c["timeline_in_frames"])),
                    "name": f"Scene {c['scene_id']} ({c['id']})",
                    "note": f"scene_id={c['scene_id']} transition={c['transition_in']}",
                })
                prev_scene = c["scene_id"]
    markers.sort(key=lambda m: m["frame"])
    return markers


def _format_name_fcpxml(width: int, height: int, fps: int) -> str:
    if (width, height) == (1920, 1080) and fps in (24, 25, 30):
        return f"FFVideoFormat1080p{fps}"
    if (width, height) == (3840, 2160) and fps in (24, 25, 30):
        return f"FFVideoFormat3840x2160p{fps}"
    if (width, height) == (1280, 720) and fps in (24, 25, 30):
        return f"FFVideoFormat720p{fps}"
    return "FFVideoFormatRateUndefined"


def export_fcpxml(
    edit_ir: dict[str, Any],
    base_dir: Path,
    out_path: Path,
    *,
    probe_cache: dict[Path, dict[str, Any]] | None = None,
) -> Path:
    """Export valid FCPXML 1.10 with 24fps rational time, 4-stem lanes, J/L-cut offsets, and markers."""
    fps = int(edit_ir.get("fps", 24))
    width = int(edit_ir["width"])
    height = int(edit_ir["height"])
    total_frames = int(edit_ir["total_frames"])
    project_name = str(edit_ir.get("project_name") or out_path.stem)
    cache = probe_cache if probe_cache is not None else {}

    clips = _collect_clips(edit_ir, base_dir)
    audio_events = _collect_audio_events(edit_ir, base_dir)
    markers = _collect_markers(edit_ir, clips)
    decoupled_audio = bool(audio_events)

    # Register unique resources
    root = ET.Element("fcpxml", {"version": "1.10"})
    resources = ET.SubElement(root, "resources")
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": _format_name_fcpxml(width, height, fps),
            "frameDuration": fcpxml_frame_duration(fps),
            "width": str(width),
            "height": str(height),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    # Compute required minimum duration per asset path
    video_min_frames: dict[Path, int] = {}
    for c in clips:
        need = max(c["src_out_frames"], c["src_in_frames"] + c["timeline_duration_frames"])
        video_min_frames[c["media_path"]] = max(video_min_frames.get(c["media_path"], 0), need)

    audio_min_frames: dict[Path, int] = {}
    for ev in audio_events:
        need = ev["src_in_frames"] + ev["duration_frames"]
        audio_min_frames[ev["path"]] = max(audio_min_frames.get(ev["path"], 0), need)

    asset_ids: dict[tuple[str, Path], str] = {}
    next_r = 2

    def register_video(p: Path) -> str:
        nonlocal next_r
        key = ("v", p)
        if key in asset_ids:
            return asset_ids[key]
        rid = f"r{next_r}"
        next_r += 1
        meta = _probe_media_meta(p, fps, cache)
        dur_f = max(video_min_frames.get(p, 1), meta["duration_frames"])
        attrs = {
            "id": rid,
            "name": p.name,
            "uid": _det_uuid(f"video:{p}"),
            "start": "0s",
            "duration": frames_to_fcpxml_time(dur_f, fps),
            "hasVideo": "1",
            "hasAudio": "0" if decoupled_audio else ("1" if meta["has_audio"] else "0"),
            "format": "r1",
        }
        if attrs["hasAudio"] == "1":
            attrs["audioSources"] = "1"
            attrs["audioChannels"] = str(meta["audio_channels"])
            attrs["audioRate"] = str(meta["audio_rate"])
        asset_el = ET.SubElement(resources, "asset", attrs)
        ET.SubElement(asset_el, "media-rep", {"kind": "original-media", "src": path_to_file_uri(p)})
        asset_ids[key] = rid
        return rid

    def register_audio(p: Path) -> str:
        nonlocal next_r
        key = ("a", p)
        if key in asset_ids:
            return asset_ids[key]
        rid = f"r{next_r}"
        next_r += 1
        meta = _probe_media_meta(p, fps, cache)
        dur_f = max(audio_min_frames.get(p, 1), meta["duration_frames"])
        asset_el = ET.SubElement(
            resources,
            "asset",
            {
                "id": rid,
                "name": p.name,
                "uid": _det_uuid(f"audio:{p}"),
                "start": "0s",
                "duration": frames_to_fcpxml_time(dur_f, fps),
                "hasVideo": "0",
                "hasAudio": "1",
                "audioSources": "1",
                "audioChannels": str(meta["audio_channels"] or 2),
                "audioRate": str(meta["audio_rate"] or 48000),
            },
        )
        ET.SubElement(asset_el, "media-rep", {"kind": "original-media", "src": path_to_file_uri(p)})
        asset_ids[key] = rid
        return rid

    for c in clips:
        register_video(c["media_path"])
    for ev in audio_events:
        register_audio(ev["path"])

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", {"name": f"{project_name}_Event"})
    project = ET.SubElement(event, "project", {"name": project_name})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": frames_to_fcpxml_time(total_frames, fps),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    # Build contiguous primary video spine + anchor index for connected audio & markers
    spine_entries: list[dict[str, Any]] = []
    cursor = 0
    for c in clips:
        tl_in = c["timeline_in_frames"]
        tl_dur = c["timeline_duration_frames"]
        if tl_in > cursor:
            gap_dur = tl_in - cursor
            gap_el = ET.SubElement(
                spine,
                "gap",
                {
                    "name": "Gap",
                    "offset": frames_to_fcpxml_time(cursor, fps),
                    "duration": frames_to_fcpxml_time(gap_dur, fps),
                    "start": "0s",
                },
            )
            spine_entries.append({
                "element": gap_el,
                "tl_in": cursor,
                "tl_out": tl_in,
                "src_in": 0,
            })
            cursor = tl_in

        rid = asset_ids[("v", c["media_path"])]
        clip_attrs = {
            "name": c["id"],
            "ref": rid,
            "offset": frames_to_fcpxml_time(cursor, fps),
            "duration": frames_to_fcpxml_time(tl_dur, fps),
            "start": frames_to_fcpxml_time(c["src_in_frames"], fps),
            "format": "r1",
            "tcFormat": "NDF",
        }
        clip_el = ET.SubElement(spine, "asset-clip", clip_attrs)
        if abs(c["speed"] - 1.0) > 1e-4 and (c["src_out_frames"] - c["src_in_frames"]) != tl_dur:
            tmap = ET.SubElement(clip_el, "timeMap")
            ET.SubElement(
                tmap,
                "timept",
                {"time": "0s", "value": frames_to_fcpxml_time(c["src_in_frames"], fps), "interp": "linear"},
            )
            ET.SubElement(
                tmap,
                "timept",
                {"time": frames_to_fcpxml_time(tl_dur, fps), "value": frames_to_fcpxml_time(c["src_out_frames"], fps), "interp": "linear"},
            )
        note_parts = [f"scene={c['scene_id']}"]
        if c["transition_in"] and c["transition_in"] != "cut":
            note_parts.append(f"transition_in={c['transition_in']}")
        if c["j_cut_frames"]:
            note_parts.append(f"j_cut={c['j_cut_frames']}f")
        if c["l_cut_frames"]:
            note_parts.append(f"l_cut={c['l_cut_frames']}f")
        note_el = ET.SubElement(clip_el, "note")
        note_el.text = " | ".join(note_parts)

        spine_entries.append({
            "element": clip_el,
            "tl_in": cursor,
            "tl_out": cursor + tl_dur,
            "src_in": c["src_in_frames"],
        })
        cursor += tl_dur

    if cursor < total_frames:
        gap_el = ET.SubElement(
            spine,
            "gap",
            {
                "name": "Gap",
                "offset": frames_to_fcpxml_time(cursor, fps),
                "duration": frames_to_fcpxml_time(total_frames - cursor, fps),
                "start": "0s",
            },
        )
        spine_entries.append({
            "element": gap_el,
            "tl_in": cursor,
            "tl_out": total_frames,
            "src_in": 0,
        })

    def find_anchor(tl_frame: int) -> dict[str, Any]:
        for entry in spine_entries:
            if entry["tl_in"] <= tl_frame < entry["tl_out"]:
                return entry
        return spine_entries[-1]

    # Attach decoupled 4-stem audio events on negative lanes with exact parent-local offsets
    for ev in audio_events:
        anchor = find_anchor(ev["timeline_in_frames"])
        parent_local_offset = anchor["src_in"] + (ev["timeline_in_frames"] - anchor["tl_in"])
        rid = asset_ids[("a", ev["path"])]
        ET.SubElement(
            anchor["element"],
            "asset-clip",
            {
                "name": ev["name"],
                "ref": rid,
                "lane": str(ev["lane"]),
                "offset": frames_to_fcpxml_time(parent_local_offset, fps),
                "duration": frames_to_fcpxml_time(ev["duration_frames"], fps),
                "start": frames_to_fcpxml_time(ev["src_in_frames"], fps),
                "role": ev["role"],
                "audioRole": ev["role"],
            },
        )

    # Attach timeline markers (parent-local start time)
    for m in markers:
        anchor = find_anchor(m["frame"])
        local_start = anchor["src_in"] + (m["frame"] - anchor["tl_in"])
        m_attrs = {
            "start": frames_to_fcpxml_time(local_start, fps),
            "duration": frames_to_fcpxml_time(1, fps),
            "value": m["name"],
        }
        if m["note"]:
            m_attrs["note"] = m["note"]
        ET.SubElement(anchor["element"], "marker", m_attrs)

    ET.indent(root, space="  ")
    xml_text = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(
        root, encoding="unicode"
    ) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml_text, encoding="utf-8")
    return out_path


def _otio_rt(frames: int | float, fps: int) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(fps), "value": float(frames)}


def _otio_range(start_frames: int | float, dur_frames: int | float, fps: int) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": _otio_rt(start_frames, fps),
        "duration": _otio_rt(dur_frames, fps),
    }


def _otio_gap(dur_frames: int, fps: int) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Gap.1",
        "metadata": {},
        "name": "",
        "source_range": _otio_range(0, dur_frames, fps),
        "effects": [],
        "markers": [],
        "enabled": True,
    }


def _otio_clip(
    name: str,
    media_path: Path,
    src_in: int,
    dur: int,
    avail_frames: int,
    fps: int,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ext_ref = {
        "OTIO_SCHEMA": "ExternalReference.1",
        "metadata": {},
        "name": media_path.name,
        "available_range": _otio_range(0, max(avail_frames, src_in + dur), fps),
        "available_image_bounds": None,
        "target_url": path_to_file_uri(media_path),
    }
    return {
        "OTIO_SCHEMA": "Clip.2",
        "metadata": metadata or {},
        "name": name,
        "source_range": _otio_range(src_in, dur, fps),
        "effects": [],
        "markers": [],
        "enabled": True,
        "media_references": {"DEFAULT_MEDIA": ext_ref},
        "active_media_reference_key": "DEFAULT_MEDIA",
    }


def export_otio(
    edit_ir: dict[str, Any],
    base_dir: Path,
    out_path: Path,
    *,
    probe_cache: dict[Path, dict[str, Any]] | None = None,
) -> Path:
    """Export native OpenTimelineIO JSON (`Timeline.1` -> `Stack.1` -> `Track.1` V1 + A1..A4)."""
    fps = int(edit_ir.get("fps", 24))
    total_frames = int(edit_ir["total_frames"])
    project_name = str(edit_ir.get("project_name") or out_path.stem)
    cache = probe_cache if probe_cache is not None else {}

    clips = _collect_clips(edit_ir, base_dir)
    audio_events = _collect_audio_events(edit_ir, base_dir)
    markers = _collect_markers(edit_ir, clips)

    # V1 track
    v_children: list[dict[str, Any]] = []
    cursor = 0
    for c in clips:
        if c["timeline_in_frames"] > cursor:
            v_children.append(_otio_gap(c["timeline_in_frames"] - cursor, fps))
            cursor = c["timeline_in_frames"]
        meta = _probe_media_meta(c["media_path"], fps, cache)
        avail = max(meta["duration_frames"], c["src_out_frames"], c["src_in_frames"] + c["timeline_duration_frames"])
        clip_meta: dict[str, Any] = {
            "scene_id": c["scene_id"],
            "speed": c["speed"],
            "transition_in": c["transition_in"],
        }
        if c["cdl"]:
            clip_meta["cdl"] = c["cdl"]
        v_children.append(
            _otio_clip(
                c["id"],
                c["media_path"],
                c["src_in_frames"],
                c["timeline_duration_frames"],
                avail,
                fps,
                metadata=clip_meta,
            )
        )
        cursor += c["timeline_duration_frames"]
    if cursor < total_frames:
        v_children.append(_otio_gap(total_frames - cursor, fps))

    otio_markers = [
        {
            "OTIO_SCHEMA": "Marker.2",
            "metadata": {"note": m["note"]},
            "name": m["name"],
            "color": "CYAN",
            "marked_range": _otio_range(m["frame"], 1, fps),
        }
        for m in markers
    ]

    v_track = {
        "OTIO_SCHEMA": "Track.1",
        "metadata": {},
        "name": "V1",
        "source_range": None,
        "effects": [],
        "markers": otio_markers,
        "enabled": True,
        "children": v_children,
        "kind": "Video",
    }

    # Audio tracks grouped by collision-free lane
    tracks: list[dict[str, Any]] = [v_track]
    by_lane: dict[int, list[dict[str, Any]]] = {}
    for ev in audio_events:
        by_lane.setdefault(ev["lane"], []).append(ev)

    canonical_lanes_order = sorted(by_lane.keys(), key=lambda x: abs(x))
    for lane_id in canonical_lanes_order:
        evs = sorted(by_lane[lane_id], key=lambda e: e["timeline_in_frames"])
        primary_role = evs[0]["role"]
        base_name = ROLE_TRACK_NAMES.get(primary_role, f"A{abs(lane_id)}_Audio")
        track_name = base_name if lane_id >= -4 else f"{base_name}_Sub{abs(lane_id)}"
        a_children: list[dict[str, Any]] = []
        a_cursor = 0
        for ev in evs:
            if ev["timeline_in_frames"] > a_cursor:
                a_children.append(_otio_gap(ev["timeline_in_frames"] - a_cursor, fps))
                a_cursor = ev["timeline_in_frames"]
            meta = _probe_media_meta(ev["path"], fps, cache)
            avail = max(meta["duration_frames"], ev["src_in_frames"] + ev["duration_frames"])
            a_children.append(
                _otio_clip(
                    ev["name"],
                    ev["path"],
                    ev["src_in_frames"],
                    ev["duration_frames"],
                    avail,
                    fps,
                    metadata={"role": ev["role"], "lane": ev["lane"]},
                )
            )
            a_cursor += ev["duration_frames"]
        if a_cursor < total_frames:
            a_children.append(_otio_gap(total_frames - a_cursor, fps))
        tracks.append({
            "OTIO_SCHEMA": "Track.1",
            "metadata": {"role": primary_role, "lane": lane_id},
            "name": track_name,
            "source_range": None,
            "effects": [],
            "markers": [],
            "enabled": True,
            "children": a_children,
            "kind": "Audio",
        })

    timeline = {
        "OTIO_SCHEMA": "Timeline.1",
        "metadata": {
            "schema_version": edit_ir.get("schema_version", "flow_edit_ir.v1"),
            "width": int(edit_ir["width"]),
            "height": int(edit_ir["height"]),
            "aspect_ratio": edit_ir.get("aspect_ratio", ""),
            "optical_preset": edit_ir.get("optical_preset"),
            "audio_profile": edit_ir.get("audio_profile"),
        },
        "name": project_name,
        "global_start_time": _otio_rt(0, fps),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "metadata": {},
            "name": "tracks",
            "source_range": None,
            "effects": [],
            "markers": [],
            "enabled": True,
            "children": tracks,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def export_edl(edit_ir: dict[str, Any], base_dir: Path, out_path: Path) -> Path:
    """Export CMX 3600 non-drop 24fps SMPTE EDL."""
    fps = int(edit_ir.get("fps", 24))
    project_name = str(edit_ir.get("project_name") or out_path.stem)
    clips = _collect_clips(edit_ir, base_dir)

    lines = [
        f"TITLE: {project_name}",
        "FCM: NON-DROP FRAME",
        "",
    ]
    for i, c in enumerate(clips, 1):
        reel = re.sub(r"[^A-Za-z0-9_]", "", c["id"])[:8].upper() or f"AX{i:02d}"
        src_in_tc = frames_to_smpte(c["src_in_frames"], fps, tc_offset_hours=0)
        src_out_frames = c["src_in_frames"] + c["timeline_duration_frames"]
        src_out_tc = frames_to_smpte(src_out_frames, fps, tc_offset_hours=0)
        rec_in_tc = frames_to_smpte(c["timeline_in_frames"], fps, tc_offset_hours=1)
        rec_out_tc = frames_to_smpte(c["timeline_in_frames"] + c["timeline_duration_frames"], fps, tc_offset_hours=1)
        lines.append(f"{i:03d}  {reel:<8s} V     C        {src_in_tc} {src_out_tc} {rec_in_tc} {rec_out_tc}")
        lines.append(f"* FROM CLIP NAME: {c['media_path'].name}")
        lines.append(f"* SOURCE FILE: {c['media_path']}")
        comment_parts = [f"SCENE={c['scene_id']}", f"SPEED={c['speed']:.4f}"]
        if c["transition_in"] and c["transition_in"] != "cut":
            comment_parts.append(f"TRANSITION_IN={c['transition_in']}")
        if c["j_cut_frames"]:
            comment_parts.append(f"J_CUT={c['j_cut_frames']}F")
        if c["l_cut_frames"]:
            comment_parts.append(f"L_CUT={c['l_cut_frames']}F")
        lines.append(f"* COMMENT: {' '.join(comment_parts)}")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def export_jianying_draft(
    edit_ir: dict[str, Any],
    base_dir: Path,
    draft_dir: Path,
    *,
    probe_cache: dict[Path, dict[str, Any]] | None = None,
) -> Path:
    """Export JianYing / CapCut desktop draft (`draft_content.json` + `draft_meta_info.json`)."""
    fps = int(edit_ir.get("fps", 24))
    width = int(edit_ir["width"])
    height = int(edit_ir["height"])
    total_frames = int(edit_ir["total_frames"])
    total_us = frames_to_us(total_frames, fps)
    project_name = str(edit_ir.get("project_name") or draft_dir.name)
    aspect_ratio = str(edit_ir.get("aspect_ratio") or f"{width}:{height}")
    cache = probe_cache if probe_cache is not None else {}

    clips = _collect_clips(edit_ir, base_dir)
    audio_events = _collect_audio_events(edit_ir, base_dir)
    subtitles = list(edit_ir.get("subtitles") or [])

    videos_mat: list[dict[str, Any]] = []
    audios_mat: list[dict[str, Any]] = []
    texts_mat: list[dict[str, Any]] = []
    speeds_mat: list[dict[str, Any]] = []
    video_mat_map: dict[Path, str] = {}
    audio_mat_map: dict[Path, str] = {}

    def ensure_video_mat(p: Path, min_frames: int) -> str:
        if p in video_mat_map:
            return video_mat_map[p]
        mid = _det_uuid(f"jy:video:{p}")
        meta = _probe_media_meta(p, fps, cache)
        dur_f = max(min_frames, meta["duration_frames"])
        videos_mat.append({
            "id": mid,
            "type": "video",
            "material_name": p.name,
            "path": str(p),
            "width": meta["width"] or width,
            "height": meta["height"] or height,
            "duration": frames_to_us(dur_f, fps),
            "crop_ratio": "free",
            "category_name": "local",
            "has_audio": False if audio_events else bool(meta["has_audio"]),
        })
        video_mat_map[p] = mid
        return mid

    def ensure_audio_mat(p: Path, min_frames: int, name: str) -> str:
        if p in audio_mat_map:
            return audio_mat_map[p]
        mid = _det_uuid(f"jy:audio:{p}")
        meta = _probe_media_meta(p, fps, cache)
        dur_f = max(min_frames, meta["duration_frames"])
        audios_mat.append({
            "id": mid,
            "type": "extract_music",
            "name": name,
            "path": str(p),
            "duration": frames_to_us(dur_f, fps),
            "category_name": "local",
        })
        audio_mat_map[p] = mid
        return mid

    # Video track segments (contiguous microsecond tiling avoiding rounding gaps)
    video_segments: list[dict[str, Any]] = []
    for i, c in enumerate(clips):
        mid = ensure_video_mat(c["media_path"], max(c["src_out_frames"], c["src_in_frames"] + c["timeline_duration_frames"]))
        sid = _det_uuid(f"jy:vseg:{i}:{c['id']}")
        spd_id = _det_uuid(f"jy:vspd:{i}:{c['id']}")
        speeds_mat.append({"id": spd_id, "mode": 0, "speed": c["speed"], "type": "speed"})
        t_start = frames_to_us(c["timeline_in_frames"], fps)
        t_end = frames_to_us(c["timeline_in_frames"] + c["timeline_duration_frames"], fps)
        s_start = frames_to_us(c["src_in_frames"], fps)
        s_dur = max(1, frames_to_us(c["src_out_frames"], fps) - s_start)
        video_segments.append({
            "id": sid,
            "material_id": mid,
            "extra_material_refs": [spd_id],
            "target_timerange": {"start": t_start, "duration": max(1, t_end - t_start)},
            "source_timerange": {"start": s_start, "duration": s_dur},
            "speed": c["speed"],
            "volume": 0.0 if audio_events else 1.0,
            "visible": True,
            "clip": {"alpha": 1.0, "flip": {"horizontal": False, "vertical": False},
                     "rotation": 0.0, "scale": {"x": 1.0, "y": 1.0}, "transform": {"x": 0.0, "y": 0.0}},
        })

    tracks: list[dict[str, Any]] = [
        {
            "id": _det_uuid("jy:track:video:0"),
            "type": "video",
            "attribute": 0,
            "flag": 0,
            "segments": video_segments,
        }
    ]

    # Audio tracks by collision-free lane
    by_lane: dict[int, list[dict[str, Any]]] = {}
    for ev in audio_events:
        by_lane.setdefault(ev["lane"], []).append(ev)

    for lane_id in sorted(by_lane.keys(), key=lambda x: abs(x)):
        segs: list[dict[str, Any]] = []
        for idx, ev in enumerate(sorted(by_lane[lane_id], key=lambda e: e["timeline_in_frames"])):
            mid = ensure_audio_mat(ev["path"], ev["src_in_frames"] + ev["duration_frames"], ev["name"])
            t_start = frames_to_us(ev["timeline_in_frames"], fps)
            t_end = frames_to_us(ev["timeline_in_frames"] + ev["duration_frames"], fps)
            s_start = frames_to_us(ev["src_in_frames"], fps)
            s_dur = max(1, t_end - t_start)
            segs.append({
                "id": _det_uuid(f"jy:aseg:{lane_id}:{idx}:{ev['name']}"),
                "material_id": mid,
                "extra_material_refs": [],
                "target_timerange": {"start": t_start, "duration": max(1, t_end - t_start)},
                "source_timerange": {"start": s_start, "duration": s_dur},
                "speed": 1.0,
                "volume": 1.0,
                "visible": True,
            })
        tracks.append({
            "id": _det_uuid(f"jy:track:audio:{lane_id}"),
            "type": "audio",
            "attribute": 0,
            "flag": 0,
            "segments": segs,
        })

    # Text / Subtitle track with strict UTF-16 byte-offset ranges
    text_segments: list[dict[str, Any]] = []
    for idx, sub in enumerate(subtitles):
        text = str(sub.get("text") or "").strip()
        if not text:
            continue
        start_us = max(0, round(float(sub.get("start_s", 0.0)) * 1_000_000))
        end_us = min(total_us, round(float(sub.get("end_s", 0.0)) * 1_000_000))
        if end_us <= start_us:
            continue
        utf16_len = len(text.encode("utf-16-le")) // 2
        tid = _det_uuid(f"jy:text:{idx}:{start_us}:{text}")
        content_payload = {
            "text": text,
            "styles": [
                {
                    "range": [0, utf16_len],
                    "size": 7.0,
                    "bold": False,
                    "italic": False,
                    "underline": False,
                    "fill": {"alpha": 1.0, "content": {"render_type": "solid", "solid": {"alpha": 1.0, "color": [0.97, 0.98, 1.0]}}},
                    "strokes": [{"width": 0.06, "content": {"solid": {"alpha": 1.0, "color": [0.05, 0.04, 0.04]}}}],
                    "font": {"id": "", "path": ""},
                }
            ],
        }
        texts_mat.append({
            "id": tid,
            "type": "subtitle",
            "content": json.dumps(content_payload, ensure_ascii=False),
            "alignment": 1,
            "font_size": 7.0,
            "global_alpha": 1.0,
            "line_spacing": 0.02,
            "letter_spacing": 0.0,
        })
        # Place vertical subtitles safely above Douyin bottom 22% UI zone (y ~ -0.54 in JianYing [-1, 1] coords)
        y_pos = -0.54 if height > width else -0.78
        text_segments.append({
            "id": _det_uuid(f"jy:tseg:{idx}:{start_us}"),
            "material_id": tid,
            "extra_material_refs": [],
            "target_timerange": {"start": start_us, "duration": end_us - start_us},
            "source_timerange": None,
            "speed": 1.0,
            "volume": 1.0,
            "visible": True,
            "clip": {"alpha": 1.0, "flip": {"horizontal": False, "vertical": False},
                     "rotation": 0.0, "scale": {"x": 1.0, "y": 1.0}, "transform": {"x": 0.0, "y": y_pos}},
        })

    if text_segments:
        tracks.append({
            "id": _det_uuid("jy:track:text:0"),
            "type": "text",
            "attribute": 0,
            "flag": 0,
            "segments": text_segments,
        })

    draft_id = _det_uuid(f"jy:draft:{project_name}")
    draft_content = {
        "id": draft_id,
        "name": project_name,
        "fps": float(fps),
        "duration": total_us,
        "canvas_config": {"width": width, "height": height, "ratio": aspect_ratio},
        "color_space": 0,
        "platform": {"os": "windows", "app_id": 3704, "app_version": "5.9.0"},
        "versions": {"draft_json": "3.6.0"},
        "materials": {
            "videos": videos_mat,
            "audios": audios_mat,
            "texts": texts_mat,
            "speeds": speeds_mat,
            "transitions": [],
            "effects": [],
            "canvases": [],
            "sound_channel_mappings": [],
            "vocal_separations": [],
        },
        "tracks": tracks,
        "extra_info": {
            "source_schema": edit_ir.get("schema_version", "flow_edit_ir.v1"),
            "optical_preset": edit_ir.get("optical_preset"),
            "audio_profile": edit_ir.get("audio_profile"),
        },
    }

    now_us = int(time.time() * 1_000_000)
    draft_meta = {
        "draft_id": draft_id,
        "draft_name": project_name,
        "draft_fold_path": str(draft_dir.resolve()),
        "draft_root_path": str(draft_dir.resolve().parent),
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_duration": total_us,
        "draft_materials": [
            {"type": 0, "value": [{"file_Path": v["path"], "duration": v["duration"], "width": v["width"], "height": v["height"]} for v in videos_mat]},
            {"type": 8, "value": [{"file_Path": a["path"], "duration": a["duration"]} for a in audios_mat]},
        ],
    }

    draft_dir.mkdir(parents=True, exist_ok=True)
    content_path = draft_dir / "draft_content.json"
    meta_path = draft_dir / "draft_meta_info.json"
    content_path.write_text(json.dumps(draft_content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps(draft_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return content_path


def _write_srt_from_ir(subtitles: list[dict[str, Any]], out_path: Path) -> Path:
    blocks: list[str] = []
    for idx, sub in enumerate(subtitles, 1):
        text = str(sub.get("text") or "").strip()
        if not text:
            continue
        start_s = float(sub.get("start_s", 0.0))
        end_s = float(sub.get("end_s", 0.0))
        blocks.append(f"{idx}\n{seconds_to_srt_tc(start_s)} --> {seconds_to_srt_tc(end_s)}\n{text}\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks), encoding="utf-8-sig")
    return out_path


def _copy_or_link(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def export_resolve_pack(
    edit_ir: dict[str, Any],
    base_dir: Path,
    pack_dir: Path,
    stem: str,
    exported_files: dict[str, Path],
) -> Path:
    """Assemble a self-contained DaVinci Resolve Finish Pack with IMPORT_GUIDE.md."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for key in ("fcpxml", "otio", "edl"):
        src = exported_files.get(key)
        if src and src.is_file():
            dst = _copy_or_link(src, pack_dir / src.name)
            copied.append(dst.name)

    outputs = edit_ir.get("outputs") or {}
    # Companion SRT
    srt_src = _resolve_ir_path(outputs.get("srt_path"), base_dir)
    if srt_src and srt_src.is_file():
        dst = _copy_or_link(srt_src, pack_dir / f"{stem}.srt")
        copied.append(dst.name)
    elif edit_ir.get("subtitles"):
        dst = _write_srt_from_ir(edit_ir["subtitles"], pack_dir / f"{stem}.srt")
        copied.append(dst.name)

    # CDL & 3D LUT
    cdl_src = _resolve_ir_path(edit_ir.get("cdl_path"), base_dir)
    if cdl_src and cdl_src.is_file():
        dst = _copy_or_link(cdl_src, pack_dir / cdl_src.name)
        copied.append(dst.name)

    lut_src = _resolve_ir_path(edit_ir.get("lut_path"), base_dir)
    if lut_src and lut_src.is_file():
        dst = _copy_or_link(lut_src, pack_dir / lut_src.name)
        copied.append(dst.name)

    # Stems & mixes
    stems_dir = pack_dir / "stems"
    stems_copied: list[str] = []
    stems_map = outputs.get("stems") or {}
    for s_key in ("A1_dialogue", "A2_sfx", "A3_roomtone", "A4_music"):
        sp = _resolve_ir_path(stems_map.get(s_key), base_dir)
        if sp and sp.is_file():
            dst = _copy_or_link(sp, stems_dir / f"{s_key}{sp.suffix}")
            stems_copied.append(f"stems/{dst.name}")
    for mix_key, mix_name in (("me_wav", "me_mix.wav"), ("master_wav", "master_mix.wav")):
        mp = _resolve_ir_path(outputs.get(mix_key), base_dir)
        if mp and mp.is_file():
            dst = _copy_or_link(mp, stems_dir / mix_name)
            stems_copied.append(f"stems/{dst.name}")

    # Snapshot edit_ir
    (pack_dir / f"{stem}.edit_ir.json").write_text(
        json.dumps(edit_ir, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    fps = int(edit_ir.get("fps", 24))
    w, h = int(edit_ir["width"]), int(edit_ir["height"])
    guide = [
        f"# DaVinci Resolve Finish Pack — {edit_ir.get('project_name', stem)}",
        "",
        "## 1. Project Settings (Set BEFORE Import)",
        f"- **Timeline Resolution**: `{w} x {h}` (`{edit_ir.get('aspect_ratio', '')}`)",
        f"- **Timeline Frame Rate / Playback Rate**: `{fps} fps` (Non-Drop Frame)",
        "- **Color Science**: DaVinci YRGB, Timeline Color Space `Rec.709 (Scene)`, Output Color Space `Rec.709-A / Rec.709 (1-1-1)`",
        f"- **Audio Loudness Target**: `{edit_ir.get('target_lufs', -14.0)} LUFS` / True Peak `<= {edit_ir.get('target_tp_dbtp', -1.0)} dBTP` (`{edit_ir.get('audio_profile', 'commercial_web')}`)",
        "",
        "## 2. Import Steps (Zero Media Offline)",
        "1. Open **Media Pool** and drag in the source/conformed clips plus all WAV files inside `stems/`.",
        f"2. Import timeline via **File → Import → Timeline...** and select **`{stem}.otio`** (native Resolve track stack — cleanest J/L-cut mapping) OR **`{stem}.fcpxml`** (FCPXML 1.10 universal interchange).",
        f"3. Import subtitles via **File → Import → Subtitle...** and select **`{stem}.srt`** onto a dedicated Subtitle Track (avoids FCPXML caption style loss).",
        f"4. **Color Page**: Apply per-shot ASC CDL (`{cdl_src.name if cdl_src else 'N/A'}`) on Node 1, then apply 3D Film LUT (`{lut_src.name if lut_src else edit_ir.get('optical_preset', 'N/A')}`) on the final Print Node (or use already-baked optical clips).",
        "5. **Fairlight Page**: Confirm 4 stereo buses/tracks (`A1 Dialogue`, `A2 SFX`, `A3 RoomTone`, `A4 Music`) align cleanly and run final 20% human polish.",
        "",
        "## 3. Included Files",
        *[f"- `{name}`" for name in copied],
        *[f"- `{name}`" for name in stems_copied],
        "",
    ]
    (pack_dir / "IMPORT_GUIDE.md").write_text("\n".join(guide), encoding="utf-8")
    return pack_dir


def validate_nle_exports(nle_dir: Path, edit_ir: dict[str, Any]) -> dict[str, Any]:
    """Structurally and semantically validate all exported NLE artifacts under `nle_dir`."""
    fps = int(edit_ir.get("fps", 24))
    total_frames = int(edit_ir["total_frames"])
    errors: list[str] = []
    warnings: list[str] = []
    format_results: dict[str, Any] = {}

    def record(fmt: str, ok: bool, detail: dict[str, Any]) -> None:
        format_results[fmt] = {"ok": ok, **detail}

    # 1. Validate FCPXML 1.10
    fcpxml_files = sorted(nle_dir.glob("*.fcpxml"))
    if fcpxml_files:
        fp = fcpxml_files[0]
        f_errs: list[str] = []
        f_warns: list[str] = []
        try:
            raw_text = fp.read_text(encoding="utf-8")
            if "<!DOCTYPE fcpxml>" not in raw_text:
                f_errs.append(f"{fp.name}: missing <!DOCTYPE fcpxml>")
            tree = ET.parse(fp)
            root = tree.getroot()
            if root.tag != "fcpxml" or root.attrib.get("version") != "1.10":
                f_errs.append(f"{fp.name}: expected <fcpxml version='1.10'>, got {root.tag} {root.attrib.get('version')}")
            res = root.find("resources")
            if res is None:
                f_errs.append(f"{fp.name}: missing <resources>")
            else:
                fmt_el = res.find("format")
                if fmt_el is None:
                    f_errs.append(f"{fp.name}: missing <format>")
                else:
                    fd = parse_fcpxml_time(fmt_el.attrib.get("frameDuration", ""))
                    if fd != Fraction(1, fps):
                        f_errs.append(f"{fp.name}: format frameDuration {fd} != 1/{fps}")
                asset_ids: set[str] = set()
                missing_files: list[str] = []
                for asset in res.findall("asset"):
                    aid = asset.attrib.get("id")
                    if not aid:
                        f_errs.append(f"{fp.name}: <asset> missing id")
                        continue
                    asset_ids.add(aid)
                    for attr in ("start", "duration"):
                        if attr in asset.attrib:
                            val = parse_fcpxml_time(asset.attrib[attr])
                            if not is_frame_aligned(val, fps):
                                f_errs.append(f"{fp.name}: asset {aid} {attr}={asset.attrib[attr]} not frame-aligned")
                    mrep = asset.find("media-rep")
                    if mrep is None or mrep.attrib.get("kind") != "original-media" or not mrep.attrib.get("src"):
                        f_errs.append(f"{fp.name}: asset {aid} missing <media-rep kind='original-media' src='...'>")
                    else:
                        disk_path = file_uri_to_path(mrep.attrib["src"])
                        if not disk_path.is_file():
                            missing_files.append(str(disk_path))
                if missing_files:
                    f_errs.append(f"{fp.name}: {len(missing_files)} referenced media files missing: {missing_files[:3]}")

                seq = root.find("./library/event/project/sequence")
                if seq is None:
                    f_errs.append(f"{fp.name}: missing sequence")
                else:
                    seq_dur = parse_fcpxml_time(seq.attrib.get("duration", "0s"))
                    if seq_dur != Fraction(total_frames, fps):
                        f_errs.append(f"{fp.name}: sequence duration {seq_dur} != {total_frames}/{fps}")
                    spine = seq.find("spine")
                    if spine is None:
                        f_errs.append(f"{fp.name}: missing spine")
                    else:
                        spine_total = Fraction(0, 1)
                        lane_spans: dict[int, list[tuple[Fraction, Fraction, str]]] = {}
                        for child in list(spine):
                            if child.tag not in ("asset-clip", "gap"):
                                continue
                            c_off = parse_fcpxml_time(child.attrib.get("offset", "0s"))
                            c_dur = parse_fcpxml_time(child.attrib.get("duration", "0s"))
                            c_start = parse_fcpxml_time(child.attrib.get("start", "0s"))
                            for nm, val in (("offset", c_off), ("duration", c_dur), ("start", c_start)):
                                if not is_frame_aligned(val, fps):
                                    f_errs.append(f"{fp.name}: spine {child.tag} {nm}={val} not frame-aligned")
                            if child.tag == "asset-clip":
                                ref = child.attrib.get("ref")
                                if ref not in asset_ids:
                                    f_errs.append(f"{fp.name}: unresolved ref={ref}")
                            if c_off != spine_total:
                                f_errs.append(f"{fp.name}: non-contiguous spine offset {c_off} != {spine_total}")
                            spine_total += c_dur

                            # Validate connected clips (audio lanes) and check same-lane overlaps
                            for sub in child.findall("asset-clip"):
                                s_ref = sub.attrib.get("ref")
                                if s_ref not in asset_ids:
                                    f_errs.append(f"{fp.name}: connected clip unresolved ref={s_ref}")
                                s_lane = int(sub.attrib.get("lane", "0"))
                                s_off = parse_fcpxml_time(sub.attrib.get("offset", "0s"))
                                s_dur = parse_fcpxml_time(sub.attrib.get("duration", "0s"))
                                s_start = parse_fcpxml_time(sub.attrib.get("start", "0s"))
                                for nm, val in (("offset", s_off), ("duration", s_dur), ("start", s_start)):
                                    if not is_frame_aligned(val, fps):
                                        f_errs.append(f"{fp.name}: connected {sub.attrib.get('name')} {nm}={val} not frame-aligned")
                                # Convert parent-local offset back to sequence time
                                tl_start = c_off + (s_off - c_start)
                                tl_end = tl_start + s_dur
                                if tl_start < 0:
                                    f_errs.append(f"{fp.name}: connected clip {sub.attrib.get('name')} starts before 0s ({tl_start})")
                                lane_spans.setdefault(s_lane, []).append((tl_start, tl_end, sub.attrib.get("name", "")))

                            for mk in child.findall("marker"):
                                mk_s = parse_fcpxml_time(mk.attrib.get("start", "0s"))
                                mk_d = parse_fcpxml_time(mk.attrib.get("duration", "0s"))
                                if not (is_frame_aligned(mk_s, fps) and is_frame_aligned(mk_d, fps)):
                                    f_errs.append(f"{fp.name}: marker {mk.attrib.get('value')} not frame-aligned")

                        if spine_total != Fraction(total_frames, fps):
                            f_errs.append(f"{fp.name}: spine total {spine_total} != {total_frames}/{fps}")

                        for lane_id, spans in lane_spans.items():
                            spans.sort(key=lambda t: (t[0], t[1]))
                            for (a0, a1, n0), (b0, b1, n1) in zip(spans, spans[1:]):
                                if b0 < a1:
                                    f_errs.append(
                                        f"{fp.name}: same-lane collision on lane {lane_id}: {n0} [{a0},{a1}) vs {n1} [{b0},{b1})"
                                    )
        except Exception as exc:
            f_errs.append(f"{fp.name}: XML parse error: {exc}")
        errors.extend(f_errs)
        warnings.extend(f_warns)
        record("fcpxml", not f_errs, {"path": str(fp), "errors": f_errs, "warnings": f_warns})

    # 2. Validate OTIO
    otio_files = sorted(nle_dir.glob("*.otio"))
    if otio_files:
        op = otio_files[0]
        o_errs: list[str] = []
        try:
            doc = json.loads(op.read_text(encoding="utf-8"))
            if doc.get("OTIO_SCHEMA") != "Timeline.1":
                o_errs.append(f"{op.name}: root OTIO_SCHEMA != Timeline.1")
            stack = doc.get("tracks") or {}
            if stack.get("OTIO_SCHEMA") != "Stack.1":
                o_errs.append(f"{op.name}: tracks OTIO_SCHEMA != Stack.1")
            tracks = stack.get("children") or []
            if not tracks:
                o_errs.append(f"{op.name}: no tracks found")
            for tr in tracks:
                if tr.get("OTIO_SCHEMA") != "Track.1":
                    o_errs.append(f"{op.name}: invalid track schema {tr.get('OTIO_SCHEMA')}")
                    continue
                t_frames = 0.0
                for item in tr.get("children") or []:
                    sr = item.get("source_range") or {}
                    dur = sr.get("duration") or {}
                    val = float(dur.get("value", 0.0))
                    rate = float(dur.get("rate", fps))
                    if val <= 0:
                        o_errs.append(f"{op.name}: track {tr.get('name')} item {item.get('name')} has non-positive duration {val}")
                    t_frames += val * (fps / rate)
                    if item.get("OTIO_SCHEMA") == "Clip.2":
                        key = item.get("active_media_reference_key", "DEFAULT_MEDIA")
                        mref = (item.get("media_references") or {}).get(key) or {}
                        turl = mref.get("target_url")
                        if not turl:
                            o_errs.append(f"{op.name}: clip {item.get('name')} missing target_url")
                        else:
                            p = file_uri_to_path(turl)
                            if not p.is_file():
                                o_errs.append(f"{op.name}: missing media file {p}")
                if abs(t_frames - total_frames) > 0.01:
                    o_errs.append(f"{op.name}: track {tr.get('name')} duration {t_frames}f != {total_frames}f")
        except Exception as exc:
            o_errs.append(f"{op.name}: parse error: {exc}")
        errors.extend(o_errs)
        record("otio", not o_errs, {"path": str(op), "errors": o_errs})

    # 3. Validate CMX 3600 EDL
    edl_files = sorted(nle_dir.glob("*.edl"))
    if edl_files:
        ep = edl_files[0]
        e_errs: list[str] = []
        try:
            text = ep.read_text(encoding="utf-8")
            events = re.findall(
                r"^(\d{3})\s+\S+\s+\S+\s+\S+\s+(\d\d:\d\d:\d\d:\d\d)\s+(\d\d:\d\d:\d\d:\d\d)\s+(\d\d:\d\d:\d\d:\d\d)\s+(\d\d:\d\d:\d\d:\d\d)",
                text,
                re.M,
            )
            if not events:
                e_errs.append(f"{ep.name}: zero EDL edit events")
            else:
                prev_rec_out = None
                first_rec_in = None
                for ev_no, s_in, s_out, r_in, r_out in events:
                    ri = smpte_to_frames(r_in, fps)
                    ro = smpte_to_frames(r_out, fps)
                    si = smpte_to_frames(s_in, fps)
                    so = smpte_to_frames(s_out, fps)
                    if ro <= ri or so <= si:
                        e_errs.append(f"{ep.name}: event {ev_no} invalid TC range")
                    if first_rec_in is None:
                        first_rec_in = ri
                    if prev_rec_out is not None and ri < prev_rec_out:
                        e_errs.append(f"{ep.name}: event {ev_no} record TC overlaps previous event")
                    prev_rec_out = ro
                span = (prev_rec_out - first_rec_in) if (prev_rec_out is not None and first_rec_in is not None) else 0
                if span != total_frames:
                    e_errs.append(f"{ep.name}: EDL record span {span}f != {total_frames}f")
        except Exception as exc:
            e_errs.append(f"{ep.name}: parse error: {exc}")
        errors.extend(e_errs)
        record("edl", not e_errs, {"path": str(ep), "errors": e_errs})

    # 4. Validate JianYing draft
    jy_content = nle_dir / "jianying_draft" / "draft_content.json"
    jy_meta = nle_dir / "jianying_draft" / "draft_meta_info.json"
    if jy_content.is_file():
        j_errs: list[str] = []
        try:
            doc = json.loads(jy_content.read_text(encoding="utf-8"))
            if not jy_meta.is_file():
                j_errs.append("jianying_draft: missing draft_meta_info.json")
            else:
                json.loads(jy_meta.read_text(encoding="utf-8"))
            expected_us = frames_to_us(total_frames, fps)
            frame_tol_us = math.ceil(1_000_000 / fps)
            if abs(int(doc.get("duration", 0)) - expected_us) > frame_tol_us:
                j_errs.append(f"jianying_draft: duration {doc.get('duration')}us != {expected_us}us")
            mats = doc.get("materials") or {}
            mat_ids: set[str] = set()
            for bucket in ("videos", "audios", "texts"):
                for m in mats.get(bucket) or []:
                    mat_ids.add(m["id"])
                    if bucket in ("videos", "audios"):
                        if not Path(m.get("path", "")).is_file():
                            j_errs.append(f"jianying_draft: missing {bucket} path {m.get('path')}")
                    if bucket == "texts":
                        payload = json.loads(m["content"])
                        t_str = payload.get("text", "")
                        expected_utf16 = len(t_str.encode("utf-16-le")) // 2
                        rng = (payload.get("styles") or [{}])[0].get("range")
                        if rng != [0, expected_utf16]:
                            j_errs.append(f"jianying_draft: text UTF-16 range {rng} != [0, {expected_utf16}]")
            for tr in doc.get("tracks") or []:
                segs = tr.get("segments") or []
                for s in segs:
                    if s.get("material_id") not in mat_ids:
                        j_errs.append(f"jianying_draft: unresolved material_id {s.get('material_id')}")
                if tr.get("type") == "video" and segs:
                    end_us = max(s["target_timerange"]["start"] + s["target_timerange"]["duration"] for s in segs)
                    if abs(end_us - expected_us) > frame_tol_us:
                        j_errs.append(f"jianying_draft: video track end {end_us}us != {expected_us}us")
        except Exception as exc:
            j_errs.append(f"jianying_draft: parse error: {exc}")
        errors.extend(j_errs)
        record("jianying", not j_errs, {"path": str(jy_content), "errors": j_errs})

    # 5. Validate Resolve Pack presence
    pack_dir = nle_dir / "resolve_pack"
    if pack_dir.is_dir():
        p_errs: list[str] = []
        if not (pack_dir / "IMPORT_GUIDE.md").is_file():
            p_errs.append("resolve_pack: missing IMPORT_GUIDE.md")
        if not list(pack_dir.glob("*.fcpxml")) and not list(pack_dir.glob("*.otio")):
            p_errs.append("resolve_pack: missing timeline file (.fcpxml or .otio)")
        errors.extend(p_errs)
        record("resolve_pack", not p_errs, {"path": str(pack_dir), "errors": p_errs})

    if not format_results:
        errors.append(f"No NLE export files found in {nle_dir}")

    return {
        "ok": not errors,
        "nle_dir": str(nle_dir),
        "errors": errors,
        "warnings": warnings,
        "formats": format_results,
    }


def export_all(
    edit_ir_path: Path,
    out_dir: Path,
    *,
    formats: tuple[str, ...] = ALL_FORMATS,
    stem: str | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    edit_ir_path = edit_ir_path.resolve(strict=True)
    edit_ir = json.loads(edit_ir_path.read_text(encoding="utf-8-sig"))
    base_dir = edit_ir_path.parent
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    file_stem = _safe_stem(stem or edit_ir.get("project_name") or edit_ir_path.stem.replace(".edit_ir", ""))

    probe_cache: dict[Path, dict[str, Any]] = {}
    exported: dict[str, Path] = {}
    fmt_set = [f.strip().lower() for f in formats if f.strip()]
    for f in fmt_set:
        if f not in ALL_FORMATS:
            raise ValueError(f"Unsupported NLE format {f!r}; choose from {', '.join(ALL_FORMATS)}")

    if "fcpxml" in fmt_set:
        exported["fcpxml"] = export_fcpxml(edit_ir, base_dir, out_dir / f"{file_stem}.fcpxml", probe_cache=probe_cache)
    if "otio" in fmt_set:
        exported["otio"] = export_otio(edit_ir, base_dir, out_dir / f"{file_stem}.otio", probe_cache=probe_cache)
    if "edl" in fmt_set:
        exported["edl"] = export_edl(edit_ir, base_dir, out_dir / f"{file_stem}.edl")
    if "jianying" in fmt_set:
        exported["jianying"] = export_jianying_draft(
            edit_ir, base_dir, out_dir / "jianying_draft", probe_cache=probe_cache
        )
    if "resolve_pack" in fmt_set:
        exported["resolve_pack"] = export_resolve_pack(
            edit_ir, base_dir, out_dir / "resolve_pack", file_stem, exported
        )

    validation = validate_nle_exports(out_dir, edit_ir) if validate else None
    result = {
        "edit_ir": str(edit_ir_path),
        "out_dir": str(out_dir),
        "stem": file_stem,
        "exported": {k: str(v) for k, v in exported.items()},
        "validation": validation,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edit-ir", required=True, type=Path, help="Path to canonical *.edit_ir.json")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for NLE exports")
    parser.add_argument(
        "--formats",
        default=",".join(ALL_FORMATS),
        help=f"Comma-separated export formats (default: {','.join(ALL_FORMATS)})",
    )
    parser.add_argument("--stem", help="Override output filename stem")
    parser.add_argument("--validate", action="store_true", help="Run structural validation and exit non-zero on error")
    parser.add_argument("--json-out", type=Path, help="Optional JSON summary report output path")
    args = parser.parse_args(argv)

    fmts = tuple(x.strip() for x in args.formats.split(",") if x.strip())
    result = export_all(
        args.edit_ir,
        args.out_dir,
        formats=fmts,
        stem=args.stem,
        validate=True,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for k, v in result["exported"].items():
        print(f"EXPORT {k:<12s} -> {v}")
    val = result["validation"] or {}
    if val.get("ok"):
        print(f"VALIDATE OK ({len(val.get('formats', {}))} formats passed)")
        return 0
    for err in val.get("errors", []):
        print(f"VALIDATE ERROR: {err}", file=sys.stderr)
    return 1 if args.validate else 0


if __name__ == "__main__":
    raise SystemExit(main())
