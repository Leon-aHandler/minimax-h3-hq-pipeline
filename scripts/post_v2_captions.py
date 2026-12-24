"""P0.3 Subtitle generation & conservative timestamp alignment via local CPU SenseVoice + Whisper.

Reuses local VoiceQA-CPU/second-asr (SenseVoice-Small INT8 ONNX via sherpa-onnx) and
ASR-CPU (faster-whisper-small / faster-whisper-large-v3-turbo on CPU).
Strictly separates source seconds vs final timeline frames (handling clip trims, retime/speed,
title card offset, cross-cuts, and xfade overlaps), protects original user wording, sentence
endings, and natural pauses, reports text/timing discrepancies, and NEVER mislabels text-length
estimation as word-level ASR.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

from post_v2_media import (
    FPS,
    decode_audio_pyav,
    feature_dict,
    resolve_local_tool_paths,
)

_PUNCT_BREAK = set("。！？!?；;，,、：:")
_STRONG_PUNCT = set("。！？!?；;")


def normalize_zh_text(text: str) -> str:
    return "".join(re.findall(r"[\u3400-\u9fffA-Za-z0-9]", re.sub(r"<[^>]*>", "", str(text or "")))).lower()


def char_diff_rate(expected: str, observed: str) -> float | None:
    left, right = normalize_zh_text(expected), normalize_zh_text(observed)
    if not left:
        return None
    prev = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        curr = [i]
        for j, b in enumerate(right, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = curr
    return round(prev[-1] / float(len(left)), 4)


def source_sec_to_timeline_frame(
    src_s: float,
    *,
    in_s: float,
    out_s: float,
    clip_tl_in_frame: int,
    clip_frames: int,
) -> int:
    """Project a source-media timestamp (seconds) to exact final 24 fps timeline frame."""
    span = max(1e-6, out_s - in_s)
    frac = (src_s - in_s) / span
    return clip_tl_in_frame + round(frac * clip_frames)


def timeline_frame_to_source_sec(
    tl_frame: int,
    *,
    in_s: float,
    out_s: float,
    clip_tl_in_frame: int,
    clip_frames: int,
) -> float:
    span = max(1e-6, out_s - in_s)
    frac = (tl_frame - clip_tl_in_frame) / float(max(1, clip_frames))
    return in_s + frac * span


class LocalAsrHub:
    """Lazy CPU-only loader for local SenseVoice (sherpa-onnx) and Faster-Whisper."""

    def __init__(self, *, whisper_model: str = "small", use_sensevoice: bool = True, use_whisper: bool = True):
        self.tools = resolve_local_tool_paths()
        self.whisper_model_choice = whisper_model
        self.use_sensevoice = use_sensevoice
        self.use_whisper = use_whisper
        self._sv = None
        self._sv_checked = False
        self._wh = None
        self._wh_checked = False
        self.errors: list[str] = []

    def _get_sensevoice(self):
        if self._sv_checked:
            return self._sv
        self._sv_checked = True
        if not self.use_sensevoice:
            return None
        sv_dir = self.tools["sensevoice_dir"]
        model = sv_dir / "model.int8.onnx"
        tokens = sv_dir / "tokens.txt"
        runtime = sv_dir / "runtime"
        if not (model.is_file() and tokens.is_file()):
            self.errors.append(f"SenseVoice missing under {sv_dir}")
            return None
        try:
            if runtime.is_dir() and str(runtime) not in sys.path:
                sys.path.insert(0, str(runtime))
            import sherpa_onnx  # type: ignore

            self._sv = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model),
                tokens=str(tokens),
                num_threads=2,
                use_itn=True,
                provider="cpu",
            )
        except Exception as exc:
            self.errors.append(f"SenseVoice init error: {exc}")
            self._sv = None
        return self._sv

    def _get_whisper(self):
        if self._wh_checked:
            return self._wh
        self._wh_checked = True
        if not self.use_whisper:
            return None
        asr_dir = self.tools["asr_cpu_dir"]
        deps = asr_dir / "deps"
        model_dir = self.tools["whisper_turbo_dir"] if self.whisper_model_choice == "turbo" else self.tools["whisper_small_dir"]
        if not (model_dir / "model.bin").is_file():
            fallback = self.tools["whisper_small_dir"]
            if (fallback / "model.bin").is_file():
                model_dir = fallback
            else:
                self.errors.append(f"Whisper model missing under {model_dir}")
                return None
        try:
            if deps.is_dir() and str(deps) not in sys.path:
                sys.path.insert(0, str(deps))
            from faster_whisper import WhisperModel  # type: ignore

            self._wh = WhisperModel(
                str(model_dir),
                device="cpu",
                compute_type="int8",
                cpu_threads=2,
                num_workers=1,
                local_files_only=True,
            )
        except Exception as exc:
            self.errors.append(f"Whisper init error: {exc}")
            self._wh = None
        return self._wh

    def transcribe_pcm16k(self, pcm16k_f32: np.ndarray, *, offset_s: float = 0.0) -> dict[str, Any]:
        """Run blind CPU ASR on 16 kHz mono float32 audio and return real token/word timestamps."""
        dur_s = len(pcm16k_f32) / 16000.0
        rms = float(np.sqrt(np.mean(pcm16k_f32.astype(np.float64) ** 2))) if len(pcm16k_f32) else 0.0
        if len(pcm16k_f32) < 1600 or rms < 1e-4:
            return {
                "has_speech": False,
                "sensevoice_text": "",
                "whisper_text": "",
                "tokens": [],
                "words": [],
                "timestamp_source": "none_silent",
                "duration_s": round(dur_s, 4),
            }

        sv_text = ""
        sv_tokens: list[dict[str, Any]] = []
        sv = self._get_sensevoice()
        if sv is not None:
            try:
                stream = sv.create_stream()
                stream.accept_waveform(16000, pcm16k_f32.astype(np.float32))
                sv.decode_stream(stream)
                res = stream.result
                sv_text = str(res.text or "").strip()
                raw_toks = list(res.tokens or [])
                raw_ts = list(res.timestamps or [])
                for i, (tok, t0) in enumerate(zip(raw_toks, raw_ts)):
                    t_start = float(t0)
                    t_end = float(raw_ts[i + 1]) if i + 1 < len(raw_ts) else min(dur_s, t_start + 0.18)
                    t_end = max(t_start + 0.04, min(dur_s, t_end))
                    clean_tok = str(tok).strip()
                    if not clean_tok:
                        continue
                    sv_tokens.append({
                        "text": clean_tok,
                        "start_s": round(offset_s + t_start, 4),
                        "end_s": round(offset_s + t_end, 4),
                        "source": "asr_sensevoice_token",
                    })
            except Exception as exc:
                self.errors.append(f"SenseVoice decode error: {exc}")

        wh_text = ""
        wh_words: list[dict[str, Any]] = []
        wh = self._get_whisper()
        if wh is not None:
            try:
                segs, _info = wh.transcribe(
                    pcm16k_f32.astype(np.float32),
                    language=None,
                    task="transcribe",
                    beam_size=5,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    word_timestamps=True,
                    vad_filter=False,
                )
                seg_texts: list[str] = []
                for seg in segs:
                    stxt = str(seg.text or "").strip()
                    if stxt:
                        seg_texts.append(stxt)
                    for w in (seg.words or []):
                        wtxt = str(getattr(w, "word", "") or "").strip()
                        ws = float(getattr(w, "start", 0.0))
                        we = float(getattr(w, "end", ws + 0.05))
                        if not wtxt or not (math.isfinite(ws) and math.isfinite(we)) or we <= ws:
                            continue
                        wh_words.append({
                            "text": wtxt,
                            "start_s": round(offset_s + max(0.0, ws), 4),
                            "end_s": round(offset_s + min(dur_s, we), 4),
                            "prob": round(float(getattr(w, "probability", 0.0) or 0.0), 4),
                            "source": "asr_whisper_word",
                        })
                wh_text = " ".join(seg_texts).strip()
            except Exception as exc:
                self.errors.append(f"Whisper decode error: {exc}")

        # Choose authoritative real timestamp stream (never fabricated!)
        if wh_words:
            ts_source = "asr_whisper_word"
        elif sv_tokens:
            ts_source = "asr_sensevoice_token"
        else:
            ts_source = "none_detected"

        primary_text = sv_text or wh_text
        return {
            "has_speech": bool(normalize_zh_text(primary_text)),
            "sensevoice_text": sv_text,
            "whisper_text": wh_text,
            "tokens": sv_tokens,
            "words": wh_words,
            "timestamp_source": ts_source,
            "duration_s": round(dur_s, 4),
        }


def _flatten_char_timeline(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map each normalized character inside real ASR word/token items to its owning item bounds.

    Important: preserves the owning real ASR item's [start_s, end_s] (sub-word interpolation
    is explicitly avoided for provenance honesty — boundary lookups snap to real ASR word/token edges).
    """
    chars: list[dict[str, Any]] = []
    for item in items:
        norm = normalize_zh_text(item["text"])
        if not norm:
            continue
        for ch in norm:
            chars.append({
                "ch": ch,
                "start_s": float(item["start_s"]),
                "end_s": float(item["end_s"]),
                "source": str(item["source"]),
            })
    return chars


def _segment_asr_to_cues(
    asr_result: dict[str, Any],
    *,
    clip_in_s: float,
    clip_out_s: float,
    max_chars: int = 16,
    pause_gap_s: float = 0.35,
    tail_pad_s: float = 0.10,
) -> list[dict[str, Any]]:
    """Segment real ASR tokens/words into clean Chinese subtitle cues."""
    # Prefer SenseVoice tokens when punctuation is present (richer Chinese punctuation),
    # or Whisper words otherwise; never fabricate timestamps.
    sv_tokens = asr_result.get("tokens") or []
    wh_words = asr_result.get("words") or []
    if wh_words and (not sv_tokens or not any(ch in _PUNCT_BREAK for t in sv_tokens for ch in t["text"])):
        items = wh_words
        source_tag = "asr_whisper_word"
    elif sv_tokens:
        items = sv_tokens
        source_tag = "asr_sensevoice_token"
    elif wh_words:
        items = wh_words
        source_tag = "asr_whisper_word"
    else:
        return []

    cues: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    buf_chars = 0

    def _flush():
        nonlocal buf, buf_chars
        if not buf:
            return
        text = "".join(x["text"] for x in buf).strip()
        if not normalize_zh_text(text):
            buf = []
            buf_chars = 0
            return
        s0 = max(clip_in_s, float(buf[0]["start_s"]) - 0.03)
        s1 = min(clip_out_s, float(buf[-1]["end_s"]) + tail_pad_s)
        if s1 - s0 < 0.28:
            s1 = min(clip_out_s, s0 + 0.32)
        if s1 > s0 + 0.04:
            cues.append({
                "start_s": round(s0, 4),
                "end_s": round(s1, 4),
                "text": text,
                "timestamp_source": source_tag,
            })
        buf = []
        buf_chars = 0

    for item in items:
        if buf:
            gap = float(item["start_s"]) - float(buf[-1]["end_s"])
            if gap >= pause_gap_s:
                _flush()
        buf.append(item)
        buf_chars += len(normalize_zh_text(item["text"]))
        txt = item["text"]
        if any(ch in _STRONG_PUNCT for ch in txt) or (buf_chars >= max_chars) or (
            buf_chars >= max(8, max_chars - 5) and any(ch in _PUNCT_BREAK for ch in txt)
        ):
            _flush()
    _flush()

    # Enforce strict non-overlap preserving natural pauses
    for i in range(1, len(cues)):
        if cues[i]["start_s"] < cues[i - 1]["end_s"] + 0.04:
            mid = round(0.5 * (cues[i - 1]["end_s"] + cues[i]["start_s"]), 4)
            cues[i - 1]["end_s"] = max(cues[i - 1]["start_s"] + 0.08, mid - 0.02)
            cues[i]["start_s"] = min(cues[i]["end_s"] - 0.08, mid + 0.02)
    return cues


def _align_existing_cues_conservatively(
    manual_cues: list[list[Any]],
    asr_result: dict[str, Any],
    *,
    clip_in_s: float,
    clip_out_s: float,
    max_shift_s: float = 0.65,
    min_similarity: float = 0.50,
    tail_pad_s: float = 0.12,
) -> tuple[list[list[Any]], list[dict[str, Any]]]:
    """Conservatively align manual cue times to real ASR word/token bounds while protecting text."""
    # Prefer Whisper words for boundary accuracy, falling back to SenseVoice tokens
    items = asr_result.get("words") or asr_result.get("tokens") or []
    char_stream = _flatten_char_timeline(items)
    stream_str = "".join(c["ch"] for c in char_stream)

    aligned_cues: list[list[Any]] = []
    audit_rows: list[dict[str, Any]] = []
    cursor = 0

    for idx, raw_cue in enumerate(manual_cues):
        orig_s = float(raw_cue[0])
        orig_e = float(raw_cue[1])
        text = str(raw_cue[2])
        speaker = raw_cue[3] if len(raw_cue) == 4 else None
        norm_cue = normalize_zh_text(text)

        new_s, new_e = orig_s, orig_e
        did_align = False
        ts_source = "manual_preserved"
        skip_reason = None
        sim = 0.0
        matched_asr_span = None

        if not char_stream or not norm_cue:
            skip_reason = "no_asr_timestamps" if not char_stream else "empty_cue"
        else:
            # Find best matching substring window inside remaining ASR character stream
            search_str = stream_str[cursor:]
            if not search_str:
                search_str = stream_str
                base_off = 0
            else:
                base_off = cursor
            matcher = SequenceMatcher(None, norm_cue, search_str, autojunk=False)
            blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
            if blocks:
                j_start = blocks[0].b
                j_end = blocks[-1].b + blocks[-1].size
                matched_sub = search_str[j_start:j_end]
                sim = SequenceMatcher(None, norm_cue, matched_sub).ratio()
                if sim >= min_similarity and j_end > j_start:
                    c_start = char_stream[base_off + j_start]
                    c_end = char_stream[base_off + j_end - 1]
                    cand_s = max(clip_in_s, c_start["start_s"] - 0.04)
                    cand_e = min(clip_out_s, c_end["end_s"] + tail_pad_s)
                    # Protect sentence ending & conservative shift cap
                    if (
                        abs(cand_s - orig_s) <= max_shift_s
                        and abs(cand_e - orig_e) <= max_shift_s
                        and cand_e > cand_s + 0.12
                    ):
                        new_s = round(cand_s, 4)
                        new_e = round(cand_e, 4)
                        did_align = abs(new_s - orig_s) > 0.02 or abs(new_e - orig_e) > 0.02
                        raw_src = c_start["source"]
                        ts_source = (
                            "manual_aligned_whisper" if "whisper" in raw_src else "manual_aligned_sensevoice"
                        )
                        cursor = base_off + j_end
                        matched_asr_span = [round(c_start["start_s"], 4), round(c_end["end_s"], 4)]
                    else:
                        skip_reason = "shift_exceeds_conservative_cap"
                else:
                    skip_reason = "low_text_similarity"
            else:
                skip_reason = "no_character_match"

        # Clamp strictly inside [clip_in_s, clip_out_s] and non-overlapping with previous cue
        new_s = max(clip_in_s, min(clip_out_s - 0.08, new_s))
        new_e = max(new_s + 0.08, min(clip_out_s, new_e))
        if aligned_cues and new_s < aligned_cues[-1][1] + 0.04:
            prev_e = aligned_cues[-1][1]
            mid = round(0.5 * (prev_e + new_s), 4)
            aligned_cues[-1][1] = max(aligned_cues[-1][0] + 0.08, min(prev_e, mid - 0.02))
            new_s = max(aligned_cues[-1][1] + 0.04, new_s)
            if new_e <= new_s + 0.08:
                new_e = min(clip_out_s, new_s + 0.10)

        out_cue = [round(new_s, 4), round(new_e, 4), text]
        if speaker is not None:
            out_cue.append(speaker)
        aligned_cues.append(out_cue)

        audit_rows.append({
            "cue_index": idx,
            "text_preserved": text,
            "original_s": [round(orig_s, 4), round(orig_e, 4)],
            "final_s": [round(new_s, 4), round(new_e, 4)],
            "start_delta_s": round(new_s - orig_s, 4),
            "end_delta_s": round(new_e - orig_e, 4),
            "aligned": did_align,
            "similarity": round(sim, 4),
            "matched_asr_span_s": matched_asr_span,
            "timestamp_source": ts_source,
            "skipped_reason": skip_reason,
        })

    return aligned_cues, audit_rows


def process_captions_v2(
    edl: dict[str, Any],
    v2_cfg: dict[str, Any],
    *,
    title_frames: int = 0,
    asr_hub: LocalAsrHub | None = None,
) -> dict[str, Any]:
    """Run P0.3 caption generation & conservative alignment across all clips in an EDL.

    Returns updated clip `subs` (source seconds), exact timeline-frame projections (handling
    trim/speed/title_frames/xfade overlaps), speech windows for P1.1 rhythm protection, and
    detailed per-clip discrepancy audit report.
    """
    c_cfg = feature_dict(v2_cfg, "captions", default_mode="align")
    mode = str(c_cfg.get("mode", "align"))
    clips = edl.get("clips") or []

    if not c_cfg.get("enabled", True) or mode == "off":
        return {
            "enabled": False,
            "mode": "off",
            "applied": False,
            "skipped_reason": "disabled_by_config",
            "clips": [],
            "updated_clip_subs": {idx: list(c.get("subs") or []) for idx, c in enumerate(clips)},
            "top_level_subs_projection": [],
            "speech_windows_timeline_s": [],
            "asr_errors": [],
        }

    hub = asr_hub or LocalAsrHub(
        whisper_model=str(c_cfg.get("whisper_model", "small")),
        use_sensevoice=bool(c_cfg.get("use_sensevoice", True)),
        use_whisper=bool(c_cfg.get("use_whisper", True)),
    )
    max_shift_s = float(c_cfg.get("max_shift_s", 0.65))
    min_similarity = float(c_cfg.get("min_similarity", 0.50))
    max_chars = int(c_cfg.get("max_chars_per_cue", 16))
    generate_missing = bool(c_cfg.get("generate_missing", True))

    # Compute exact timeline placement of every clip (accounting for title_frames and xfade overlaps)
    offset = int(title_frames)
    clip_reports: list[dict[str, Any]] = []
    updated_clip_subs: dict[int, list[list[Any]]] = {}
    speech_windows_tl: list[dict[str, Any]] = []

    for idx, c in enumerate(clips):
        cid = str(c.get("id") or f"S{idx + 1:02d}")
        src_path = Path(c["src"]).resolve()
        in_s = float(c.get("in", 0.0) or 0.0)
        out_raw = c.get("out")
        out_s = float(out_raw) if out_raw is not None else (in_s + int(c["frames"]) / FPS)
        n_frames = int(c["frames"])
        tr = c.get("transition_in")
        overlap = 0
        if isinstance(tr, str) and tr in ("dissolve", "dip_to_black"):
            overlap = 12
        elif isinstance(tr, dict) and tr.get("type") in ("dissolve", "dip_to_black"):
            overlap = int(tr.get("frames") or round(float(tr.get("duration_s", 0.5)) * FPS))
        clip_tl_in = offset - overlap
        speed = (out_s - in_s) * FPS / max(1, n_frames)

        muted = bool(c.get("mute", False) or c.get("mute_native_audio", False))
        orig_subs = [list(s) for s in (c.get("subs") or [])]

        if muted:
            updated_clip_subs[idx] = orig_subs
            clip_reports.append({
                "index": idx,
                "id": cid,
                "applied": False,
                "skipped_reason": "clip_muted",
                "source_range_s": [round(in_s, 4), round(out_s, 4)],
                "timeline_frames": [clip_tl_in, clip_tl_in + n_frames],
                "speed": round(speed, 6),
                "has_speech": False,
                "timestamp_source": "manual_preserved" if orig_subs else "none_muted",
                "cues": [],
            })
            offset = clip_tl_in + n_frames
            continue

        # Decode exact trimmed source audio [in_s, out_s) at 16 kHz mono for blind ASR
        pcm16k = decode_audio_pyav(src_path, sample_rate=16000, channels=1, start_s=in_s, end_s=out_s)
        asr = hub.transcribe_pcm16k(pcm16k.astype(np.float32), offset_s=in_s)

        # Record real speech intervals projected onto final timeline seconds (used by P1.1 rhythm!)
        speech_items = asr.get("words") or asr.get("tokens") or []
        if speech_items:
            sp_start_src = min(float(it["start_s"]) for it in speech_items)
            sp_end_src = max(float(it["end_s"]) for it in speech_items)
            tl_f0 = source_sec_to_timeline_frame(
                sp_start_src, in_s=in_s, out_s=out_s, clip_tl_in_frame=clip_tl_in, clip_frames=n_frames
            )
            tl_f1 = source_sec_to_timeline_frame(
                sp_end_src, in_s=in_s, out_s=out_s, clip_tl_in_frame=clip_tl_in, clip_frames=n_frames
            )
            speech_windows_tl.append({
                "clip_id": cid,
                "clip_index": idx,
                "source_window_s": [round(sp_start_src, 4), round(sp_end_src, 4)],
                "timeline_frames": [tl_f0, tl_f1],
                "timeline_window_s": [round(tl_f0 / FPS, 4), round(tl_f1 / FPS, 4)],
                "timestamp_source": asr["timestamp_source"],
            })

        observed_text = asr.get("sensevoice_text") or asr.get("whisper_text") or ""
        expected_text = "".join(str(s[2]) for s in orig_subs)
        diff_rate = char_diff_rate(expected_text, observed_text) if expected_text else None

        final_subs = orig_subs
        applied = False
        skipped_reason = None
        cue_audit: list[dict[str, Any]] = []

        if mode == "verify":
            skipped_reason = "verify_only_mode"
            for ci, s in enumerate(orig_subs):
                cue_audit.append({
                    "cue_index": ci,
                    "text_preserved": str(s[2]),
                    "original_s": [float(s[0]), float(s[1])],
                    "final_s": [float(s[0]), float(s[1])],
                    "aligned": False,
                    "timestamp_source": "manual_preserved",
                })
        elif mode == "generate" or (mode == "align" and not orig_subs and generate_missing):
            if asr["has_speech"]:
                gen = _segment_asr_to_cues(asr, clip_in_s=in_s, clip_out_s=out_s, max_chars=max_chars)
                if gen:
                    final_subs = [[g["start_s"], g["end_s"], g["text"]] for g in gen]
                    applied = True
                    for ci, g in enumerate(gen):
                        cue_audit.append({
                            "cue_index": ci,
                            "text_generated": g["text"],
                            "final_s": [g["start_s"], g["end_s"]],
                            "timestamp_source": g["timestamp_source"],
                        })
                else:
                    skipped_reason = "no_asr_timestamps"
            else:
                skipped_reason = "no_speech_detected"
        elif mode == "align" and orig_subs:
            aligned, cue_audit = _align_existing_cues_conservatively(
                orig_subs,
                asr,
                clip_in_s=in_s,
                clip_out_s=out_s,
                max_shift_s=max_shift_s,
                min_similarity=min_similarity,
            )
            final_subs = aligned
            applied = any(row.get("aligned") for row in cue_audit)
            if not applied:
                skipped_reason = "within_tolerance_or_unmatched"

        # Project final cues to exact timeline frames for cross-cut / transition audit
        projected_frames = []
        for s in final_subs:
            f0 = source_sec_to_timeline_frame(
                float(s[0]), in_s=in_s, out_s=out_s, clip_tl_in_frame=clip_tl_in, clip_frames=n_frames
            )
            f1 = source_sec_to_timeline_frame(
                float(s[1]), in_s=in_s, out_s=out_s, clip_tl_in_frame=clip_tl_in, clip_frames=n_frames
            )
            projected_frames.append({
                "source_s": [round(float(s[0]), 4), round(float(s[1]), 4)],
                "timeline_frames": [f0, f1],
                "timeline_s": [round(f0 / FPS, 4), round(f1 / FPS, 4)],
                "text": str(s[2]),
            })

        updated_clip_subs[idx] = final_subs
        clip_reports.append({
            "index": idx,
            "id": cid,
            "applied": applied,
            "skipped_reason": skipped_reason,
            "source_range_s": [round(in_s, 4), round(out_s, 4)],
            "timeline_frames": [clip_tl_in, clip_tl_in + n_frames],
            "speed": round(speed, 6),
            "has_speech": asr["has_speech"],
            "sensevoice_text": asr["sensevoice_text"],
            "whisper_text": asr["whisper_text"],
            "expected_text": expected_text,
            "char_diff_rate": diff_rate,
            "text_discrepancy_warning": bool(diff_rate is not None and diff_rate > 0.25),
            "timestamp_source": asr["timestamp_source"],
            "asr_word_count": len(asr.get("words") or []),
            "asr_token_count": len(asr.get("tokens") or []),
            "cues": cue_audit,
            "timeline_projection": projected_frames,
        })
        offset = clip_tl_in + n_frames

    # Audit top-level cross-cut subs (editorial timeline seconds -> final timeline frames with title offset)
    top_subs_proj = []
    for ti, raw_ts in enumerate(edl.get("subs") or []):
        a_s, b_s, line = float(raw_ts[0]), float(raw_ts[1]), str(raw_ts[2])
        f0 = title_frames + round(a_s * FPS)
        f1 = title_frames + round(b_s * FPS)
        top_subs_proj.append({
            "index": ti,
            "editorial_s": [a_s, b_s],
            "timeline_frames": [f0, f1],
            "text": line,
            "timestamp_source": "manual_top_level_preserved",
        })

    return {
        "schema_version": "post_v2_captions.v1",
        "enabled": True,
        "mode": mode,
        "applied": any(r["applied"] for r in clip_reports),
        "title_frames_offset": int(title_frames),
        "clips": clip_reports,
        "updated_clip_subs": updated_clip_subs,
        "top_level_subs_projection": top_subs_proj,
        "speech_windows_timeline_s": speech_windows_tl,
        "asr_errors": list(hub.errors),
    }
