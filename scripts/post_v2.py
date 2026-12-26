"""Shared Intelligent Post V2 orchestrator (P0 + P1 + P2) for H3, Google Flow & mixed films.

Consumes locked inputs from `post_sources.prepare(timeline)`, runs ONE shared CPU analysis
pass (cross-model color/texture, YuNet/SFace faces, SenseVoice/Whisper captions, temporal
motion/deflicker/denoise/stabilize, mask tracking/compositing, per-clip review/rollback,
rhythm analysis), and delivers the primary aspect-ratio master PLUS all `v2.variants` with
shared non-subtitle graphics, variant-specific dynamic captions, auto cover, 4-stem Murch
+ P1.4 intelligent audio, canonical `edit_ir.json`, NLE exports + validation, QC, `v2_report.json`,
and top-level `delivery.json`.

Strictly CPU-only, offline, zero silent overwrites, zero dropped clips, preserves `origin`
(original engine & SHA-256) and keeps all source & derived media relinkable on disk.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import post_color
import post_edit
import post_hooks
import post_nle
import post_qa
from post_sources import prepare
from post_v2_captions import process_captions_v2
from post_v2_color import analyze_cross_model_match, apply_color_and_texture_to_frame
from post_v2_faces import (
    LocalFaceEngine,
    analyze_clip_faces,
    apply_face_correction_to_frames,
    summarize_face_analysis_public,
)
from post_v2_graphics import (
    build_v2_captions,
    generate_auto_cover,
    prepare_shared_overlays,
)
from post_v2_masks import process_clip_masks
from post_v2_media import (
    FPS,
    SAMPLE_RATE,
    decode_audio_pyav,
    decode_clip_rgb_frames,
    encode_bt709_mp4_pyav,
    feature_dict,
    feature_enabled,
    file_sha256,
    get_ffmpeg_bins,
    normalize_v2_config,
    probe_media_pyav,
    resolve_local_tool_paths,
    write_json,
)
from post_v2_reframe import (
    compute_reframe_plan,
    render_reframed_clip,
    resolve_variant_specs,
)
from post_v2_review import evaluate_clip_candidate, render_clip_review_image
from post_v2_rhythm import analyze_and_apply_rhythm
from post_v2_temporal import process_clip_temporal


def _clip_video_source(clip: dict[str, Any]) -> tuple[Path, float, float | None]:
    ov = clip.get("video_override")
    if isinstance(ov, dict) and ov.get("src"):
        return Path(ov["src"]).resolve(), float(ov.get("in", 0.0) or 0.0), (
            float(ov["out"]) if ov.get("out") is not None else None
        )
    return Path(clip["src"]).resolve(), float(clip.get("in", 0.0) or 0.0), (
        float(clip["out"]) if clip.get("out") is not None else None
    )


def _collect_timeline_cues_frames(
    edl: dict[str, Any],
    *,
    title_frames: int = 0,
) -> list[tuple[int, int, str, str]]:
    """Build sorted final-timeline frame cues from top-level subs + per-clip subs."""
    total = int(edl["total_frames"])
    cues: list[tuple[int, int, str, str]] = []
    post_edit.add_cues(cues, edl.get("subs", []), 0, total / FPS, title_frames, total)
    offset = title_frames
    for idx, c in enumerate(edl.get("clips") or []):
        tr = post_edit._parse_transition_in(c.get("transition_in"), idx)
        ov = tr["frames"] if tr["type"] in ("dissolve", "dip_to_black", "fadewhite", "wipeleft", "wiperight", "smoothleft", "smoothright") else 0
        clip_tl_in = offset - ov
        in_s = float(c.get("in", 0.0) or 0.0)
        out_raw = c.get("out")
        out_s = float(out_raw) if out_raw is not None else (in_s + int(c["frames"]) / FPS)
        spk = str(c.get("speaker", "") or "")
        post_edit.add_cues(cues, c.get("subs", []), in_s, out_s, clip_tl_in, int(c["frames"]), default_speaker=spk)
        offset = clip_tl_in + int(c["frames"])
    return cues


def check_v2_plan(
    timeline: Path,
    edl: dict[str, Any],
    v2_cfg: dict[str, Any],
    *,
    name: str = "Film",
) -> dict[str, Any]:
    """Validate V2 configuration, local offline tools, variants, and paths without rendering."""
    post_edit._validate_stem_name(name)
    variants = resolve_variant_specs(edl, v2_cfg)
    tools = resolve_local_tool_paths()
    ff, fp = get_ffmpeg_bins()

    tool_status = {
        "ffmpeg_cli": str(ff) if ff else None,
        "ffprobe_cli": str(fp) if fp else None,
        "yunet_model": tools["yunet_model"].is_file(),
        "sface_model": tools["sface_model"].is_file(),
        "sensevoice": (tools["sensevoice_dir"] / "model.int8.onnx").is_file(),
        "whisper_small": (tools["whisper_small_dir"] / "model.bin").is_file(),
        "whisper_turbo": (tools["whisper_turbo_dir"] / "model.bin").is_file(),
        "hdemucs_weights": tools["hdemucs_weights"].is_file(),
        "vibe_analyze_music": tools["vibe_analyze_music"].is_file(),
    }

    # Validate each variant's post_edit plan statically if FFmpeg/ffprobe are available
    variant_checks: list[dict[str, Any]] = []
    for var in variants:
        v_edl = deepcopy(edl)
        v_edl["aspect_ratio"] = var["aspect_ratio"]
        v_edl["width"] = var["width"]
        v_edl["height"] = var["height"]
        if var.get("subtitle_style"):
            v_edl.setdefault("post", {})["subtitle_style"] = var["subtitle_style"]
        if ff and fp:
            post_edit.conform(
                timeline,
                timeline.parent / "_check_unused",
                name=name,
                profile="pro",
                check=True,
                prepared_edl=v_edl,
            )
        variant_checks.append({
            "name": var["name"],
            "aspect_ratio": var["aspect_ratio"],
            "width": var["width"],
            "height": var["height"],
            "ok": True,
        })

    return {
        "ok": True,
        "mode": "check",
        "v2_config": v2_cfg,
        "clip_count": len(edl["clips"]),
        "total_frames": int(edl["total_frames"]),
        "variants": variant_checks,
        "tools": tool_status,
    }


def run_shared_v2_analysis_and_clip_pipeline(
    edl: dict[str, Any],
    v2_cfg: dict[str, Any],
    *,
    base_dir: Path,
    work_media_dir: Path,
    evidence_dir: Path,
    persist_media: bool = True,
    hook_report=None,
) -> dict[str, Any]:
    """Run ONE shared V2 analysis & per-clip processing pass reused by primary + all variants."""
    started = time.perf_counter()
    clips = edl["clips"]
    post_cfg = edl.get("post") or {}
    title_frames = post_edit._resolve_slate_frames(post_cfg.get("title_card"), "post.title_card")

    # 1. P0.1 Cross-model color/texture analysis (strictly per scene_id, single BT.709 conversion)
    color_analysis = analyze_cross_model_match(clips, v2_cfg)
    color_by_idx = {int(c["index"]): c for c in color_analysis["clips"]}
    scenes_meta = color_analysis.get("scenes") or {}

    # 2. P0.3 Captions & conservative ASR alignment (SenseVoice + Whisper)
    captions_report = process_captions_v2(edl, v2_cfg, title_frames=title_frames)
    updated_edl = deepcopy(edl)
    for idx, new_subs in (captions_report.get("updated_clip_subs") or {}).items():
        updated_edl["clips"][int(idx)]["subs"] = new_subs

    # 3. Lazy YuNet/SFace face engine shared across all clips
    face_engine: LocalFaceEngine | None = None
    want_faces = feature_enabled(v2_cfg, "faces")
    need_face_tracks = want_faces or bool(v2_cfg.get("variants")) or feature_enabled(v2_cfg, "cover")
    if need_face_tracks:
        try:
            face_engine = LocalFaceEngine(score_threshold=0.62)
        except Exception:
            face_engine = None

    # 4. Decode clips once into canonical BT.709 RGB frames -> run P0.2, P1.2, P1.3, P0.1, P0.4
    decoded_originals: dict[int, list[np.ndarray]] = {}
    accepted_frames: dict[int, list[np.ndarray]] = {}
    face_analyses: dict[int, dict[str, Any]] = {}
    motion_by_id: dict[str, dict[str, Any]] = {}
    clip_reports: list[dict[str, Any]] = []
    scene_face_lumas: dict[str, list[float]] = {}
    scene_face_crs: dict[str, list[float]] = {}
    scene_face_cbs: dict[str, list[float]] = {}

    # First lightweight pass: decode clip frames & analyze faces so scene face targets can be computed
    for idx, c in enumerate(updated_edl["clips"]):
        v_src, v_in, v_out = _clip_video_source(c)
        frames_rgb, _info = decode_clip_rgb_frames(
            v_src, in_s=v_in, out_s=v_out, target_frames=int(c["frames"]), fps=FPS
        )
        decoded_originals[idx] = frames_rgb
        if face_engine is not None:
            stride = 1 if len(frames_rgb) <= 72 else 2
            fa = analyze_clip_faces(frames_rgb, engine=face_engine, sample_stride=stride)
            face_analyses[idx] = fa
            sc_id = str(c.get("scene_id") or "SC01")
            if fa.get("face_luma_median") is not None and fa.get("eligible_for_correction"):
                scene_face_lumas.setdefault(sc_id, []).append(float(fa["face_luma_median"]))
                if fa.get("face_cr_median") is not None:
                    scene_face_crs.setdefault(sc_id, []).append(float(fa["face_cr_median"]))
                if fa.get("face_cb_median") is not None:
                    scene_face_cbs.setdefault(sc_id, []).append(float(fa["face_cb_median"]))

    # Second pass: apply visual V2 stages per clip, evaluate in P0.4 review loop, rollback if needed
    derived_media_map: dict[int, Path] = {}
    for idx, c in enumerate(updated_edl["clips"]):
        cid = str(c.get("id") or f"S{idx + 1:02d}")
        scene_id = str(c.get("scene_id") or "SC01")
        orig_frames = decoded_originals[idx]
        cand_frames = [f.copy() for f in orig_frames]
        stages_applied: list[str] = []

        color_plan = color_by_idx[idx]
        scene_target = (scenes_meta.get(scene_id) or {}).get("target")
        noise_sigma = float((color_plan.get("stats_before") or {}).get("noise_sigma", 0.0))

        # P1.2 Temporal (per-clip isolated)
        cand_frames, temporal_info = process_clip_temporal(cand_frames, v2_cfg, noise_sigma=noise_sigma)
        motion_by_id[cid] = temporal_info.get("motion") or {}
        if temporal_info.get("applied"):
            stages_applied.extend(temporal_info.get("sub_stages") or ["temporal"])

        # P1.3 Mask tracking, layer compositing & small-region repair
        cand_frames, mask_info = process_clip_masks(
            c,
            cand_frames,
            v2_cfg,
            base_dir=base_dir,
            work_dir=work_media_dir / "_mask_work",
            evidence_dir=evidence_dir,
            source_color_info=color_plan.get("source_color"),
        )
        if mask_info.get("applied"):
            stages_applied.append("masks")

        # P0.2 Local feathered skin exposure & tone match (NO repainting)
        fa = face_analyses.get(idx)
        if fa is not None and want_faces:
            sc_l = scene_face_lumas.get(scene_id)
            sc_cr = scene_face_crs.get(scene_id)
            sc_cb = scene_face_cbs.get(scene_id)
            tgt_l = float(np.median(sc_l)) if sc_l and len(sc_l) > 1 else None
            tgt_cr = float(np.median(sc_cr)) if sc_cr and len(sc_cr) > 1 else None
            tgt_cb = float(np.median(sc_cb)) if sc_cb and len(sc_cb) > 1 else None
            cand_frames, face_apply_info = apply_face_correction_to_frames(
                cand_frames,
                fa,
                target_luma=tgt_l,
                target_cr=tgt_cr,
                target_cb=tgt_cb,
                v2_cfg=v2_cfg,
                engine=face_engine,
            )
            if face_apply_info.get("applied"):
                stages_applied.append("faces")
        else:
            face_apply_info = {
                "applied": False,
                "skipped_reason": "disabled_by_config" if not want_faces else "face_engine_unavailable",
                "no_face_repainting": True,
            }

        # P0.1 Cross-model bounded CDL + sharpness/texture match
        if color_plan.get("applied"):
            cand_frames = [apply_color_and_texture_to_frame(f, color_plan) for f in cand_frames]
            stages_applied.append("color_match")

        # P0.4 Review Loop (simultaneous improvement + degradation gates -> accept or rollback)
        review = evaluate_clip_candidate(
            cid,
            orig_frames,
            cand_frames,
            scene_target=scene_target,
            face_before=summarize_face_analysis_public(fa) if fa else None,
            face_apply_info=face_apply_info,
            temporal_info=temporal_info,
            mask_info=mask_info,
            stages_applied=stages_applied,
            review_cfg=v2_cfg.get("review"),
        )

        # Render side-by-side visual review frame into v2_evidence/
        mid_i = len(orig_frames) // 2
        review_png = evidence_dir / f"{cid}_review.png"
        if persist_media:
            render_clip_review_image(review_png, cid, orig_frames[mid_i], cand_frames[mid_i], review)
            review["review_image"] = str(review_png.resolve())

        # Persist accepted derived clip so primary master & NLE relink cleanly (never temp dir!)
        if review["applied"] and not review["rolled_back"]:
            final_clip_frames = cand_frames
            if persist_media:
                work_media_dir.mkdir(parents=True, exist_ok=True)
                v2_clip_mp4 = work_media_dir / f"{cid}_v2.mp4"
                h, w = final_clip_frames[0].shape[:2]
                v_src, v_in, v_out = _clip_video_source(c)
                # Preserve clip audio in derived clip so NLE inspection stays consistent
                audio_pcm = None
                if not (c.get("mute") or c.get("mute_native_audio")):
                    pcm = decode_audio_pyav(Path(c["src"]).resolve(), sample_rate=SAMPLE_RATE, channels=2, start_s=float(c.get("in", 0.0)), end_s=float(c.get("out", 0.0)) if c.get("out") is not None else None)
                    if pcm.size > 0:
                        audio_pcm = pcm
                encode_bt709_mp4_pyav(
                    final_clip_frames,
                    v2_clip_mp4,
                    width=w,
                    height=h,
                    fps=FPS,
                    audio_pcm=audio_pcm,
                    audio_sample_rate=SAMPLE_RATE,
                    crf=14,
                    preset="fast",
                )
                derived_media_map[idx] = v2_clip_mp4
        else:
            # Rolled back or skipped -> keep original clip untouched!
            final_clip_frames = orig_frames

        accepted_frames[idx] = final_clip_frames

        clip_reports.append({
            "index": idx,
            "id": cid,
            "scene_id": scene_id,
            "origin": deepcopy(c.get("origin")),
            "applied": review["applied"],
            "decision": review["decision"],
            "rolled_back": review["rolled_back"],
            "rollback_reasons": review.get("rollback_reasons") or [],
            "needs_retake": review["needs_retake"],
            "retake_reasons": review.get("retake_reasons") or [],
            "stages_applied": stages_applied if review["applied"] else [],
            "derived_media_path": str(derived_media_map[idx].resolve()) if idx in derived_media_map else None,
            "color_match": {
                k: v for k, v in color_plan.items() if k not in ("ffmpeg_filter",)
            },
            "faces": {
                "diagnostics": summarize_face_analysis_public(fa) if fa else None,
                "correction": face_apply_info,
            },
            "temporal": temporal_info,
            "masks": mask_info,
            "review": review,
        })

    # 5. P1.1 Rhythm analysis (suggest by default, safe apply when configured)
    rhythm_report = analyze_and_apply_rhythm(
        updated_edl,
        v2_cfg,
        base_dir=base_dir,
        captions_report=captions_report,
        motion_by_clip=motion_by_id,
        protected_clips=post_hooks.protected(hook_report),
    )
    post_hooks.mark_holds(hook_report, rhythm_report)
    if rhythm_report.get("mode") == "apply" and rhythm_report.get("applied"):
        updated_edl = rhythm_report["edl"]
        # Re-trim accepted_frames if rhythm safely shifted any cut boundary (within same source clip)
        for chg in rhythm_report.get("applied_changes") or []:
            c_idx = int(chg["cut_index"]) - 1
            for k_idx in (c_idx, c_idx + 1):
                c_new = updated_edl["clips"][k_idx]
                v_src, v_in, v_out = _clip_video_source(c_new)
                new_frames, _ = decode_clip_rgb_frames(
                    v_src, in_s=v_in, out_s=v_out, target_frames=int(c_new["frames"]), fps=FPS
                )
                accepted_frames[k_idx] = new_frames
                # If clip had a derived file, invalidate stale frame count so it re-encodes cleanly or uses source
                derived_media_map.pop(k_idx, None)

    return {
        "elapsed_s": round(time.perf_counter() - started, 3),
        "edl": updated_edl,
        "color_analysis": color_analysis,
        "captions": {k: v for k, v in captions_report.items() if k != "updated_clip_subs"},
        "rhythm": {k: v for k, v in rhythm_report.items() if k != "edl"},
        "clips": clip_reports,
        "accepted_frames": accepted_frames,
        "face_analyses": face_analyses,
        "derived_media_map": derived_media_map,
    }


def _build_variant_edl_and_assets(
    base_edl: dict[str, Any],
    variant: dict[str, Any],
    shared: dict[str, Any],
    v2_cfg: dict[str, Any],
    *,
    variant_dir: Path,
    name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepare one variant's EDL, reframed media, shared graphics, dynamic captions, and cover."""
    v_edl = deepcopy(base_edl)
    v_edl["aspect_ratio"] = variant["aspect_ratio"]
    v_edl["width"] = variant["width"]
    v_edl["height"] = variant["height"]
    post_cfg = v_edl.setdefault("post", {})
    if variant.get("subtitle_style"):
        post_cfg["subtitle_style"] = variant["subtitle_style"]

    v_media_dir = variant_dir / "v2_media"
    v_media_dir.mkdir(parents=True, exist_ok=True)

    # 1. Wire per-clip derived V2 media AND P2.2 Smart Reframing
    reframe_reports: list[dict[str, Any]] = []
    cover_candidates: list[dict[str, Any]] = []
    derived_map = shared["derived_media_map"]
    accepted_frames = shared["accepted_frames"]
    face_analyses = shared["face_analyses"]

    for idx, c in enumerate(v_edl["clips"]):
        cid = str(c.get("id") or f"S{idx + 1:02d}")
        frames_rgb = accepted_frames[idx]
        fa = face_analyses.get(idx)
        reframe_plan = compute_reframe_plan(
            frames_rgb,
            target_width=variant["width"],
            target_height=variant["height"],
            face_analysis=fa,
        )

        # Keep original engine/path/SHA-256 intact in origin!
        orig_in = float(c.get("in", 0.0) or 0.0)
        out_raw = c.get("out")
        orig_out = float(out_raw) if out_raw is not None else (orig_in + int(c["frames"]) / FPS)
        audio_src = Path(c["src"]).resolve()

        clip_frames_for_cover = frames_rgb
        if reframe_plan["mode"] == "wide_safe_pad":
            # Multi-face or lost-target safety -> preserve full wide frame via pad
            c["fit"] = "pad"
            if idx in derived_map:
                v2_mp4 = derived_map[idx]
                c["video_override"] = {
                    "src": str(v2_mp4.resolve()),
                    "in": 0.0,
                    "fit": "pad",
                }
        elif reframe_plan.get("applied") and reframe_plan.get("is_dynamic"):
            # Per-frame smooth dynamic reframing -> persist relinkable clip in variant's v2_media/
            rf_mp4 = v_media_dir / f"{cid}_{variant['name']}_reframe.mp4"
            clip_frames_for_cover, _ = render_reframed_clip(
                frames_rgb,
                reframe_plan,
                rf_mp4,
                audio_source_path=audio_src if not (c.get("mute") or c.get("mute_native_audio")) else None,
                in_s=orig_in,
                out_s=orig_out,
                fps=FPS,
            )
            c["video_override"] = {
                "src": str(rf_mp4.resolve()),
                "in": 0.0,
                "fit": "crop",
            }
            reframe_plan["rendered_path"] = str(rf_mp4.resolve())
        else:
            # Passthrough or static crop_box
            if reframe_plan.get("static_crop_box"):
                c["crop_box"] = reframe_plan["static_crop_box"]
            if idx in derived_map:
                v2_mp4 = derived_map[idx]
                ov_dict: dict[str, Any] = {
                    "src": str(v2_mp4.resolve()),
                    "in": 0.0,
                    "fit": c.get("fit", "auto"),
                }
                if reframe_plan.get("static_crop_box"):
                    ov_dict["crop_box"] = reframe_plan["static_crop_box"]
                c["video_override"] = ov_dict

        # Sample up to 3 frames per clip for P2.1 Auto Cover selection
        n_f = len(clip_frames_for_cover)
        if n_f > 0:
            for frac in (0.25, 0.50, 0.75):
                fi = max(0, min(n_f - 1, int(round(n_f * frac))))
                prev_f = clip_frames_for_cover[fi - 1] if fi > 0 else None
                tr = (fa.get("track") or [])[fi] if (fa and fi < len(fa.get("track") or [])) else None
                cover_candidates.append({
                    "clip_id": cid,
                    "frame_index": fi,
                    "frame_rgb": clip_frames_for_cover[fi],
                    "prev_rgb": prev_f,
                    "face_det": tr,
                })

        reframe_reports.append({
            "clip_id": cid,
            **{k: v for k, v in reframe_plan.items() if k not in ("x0_per_frame", "y0_per_frame")},
        })

    # V2 P0.1 + P0.4 already own per-scene color matching and rollback decisions.
    # Disable duplicate post_edit color_match when V2 match ran so accepted clips aren't
    # double-graded and rolled-back clips aren't silently re-graded.
    if feature_enabled(v2_cfg, "match"):
        post_cfg["color_match"] = False

    # 2. P2.1 Shared non-subtitle graphics overlays (shared between clean & burned masters!)
    overlays, graphics_meta = prepare_shared_overlays(
        v2_cfg, width=variant["width"], height=variant["height"], media_dir=v_media_dir
    )
    if overlays:
        post_cfg["shared_overlays"] = overlays

    # 3. P2.1 Dynamic Chinese captions + keyword highlighting + independent safe-zone check
    title_frames = post_edit._resolve_slate_frames(post_cfg.get("title_card"), "post.title_card")
    end_frames = post_edit._resolve_slate_frames(post_cfg.get("end_card"), "post.end_card")
    final_total = int(v_edl["total_frames"]) + title_frames + end_frames
    cues = _collect_timeline_cues_frames(v_edl, title_frames=title_frames)
    captions_pkg = build_v2_captions(
        cues,
        final_total,
        aspect_ratio=variant["aspect_ratio"],
        letterbox_bar_px=variant["letterbox_bar_px"],
        out_height=variant["height"],
        graphics_cfg=feature_dict(v2_cfg, "graphics"),
        subtitle_style_override=post_cfg.get("subtitle_style"),
        font_override=post_cfg.get("subtitle_font"),
    )
    post_cfg["subtitle_style"] = captions_pkg["subtitle_style"]
    if feature_enabled(v2_cfg, "graphics"):
        post_cfg["custom_captions"] = {
            "srt": captions_pkg["srt"],
            "ass": captions_pkg["ass"],
            "subtitles": captions_pkg["subtitles"],
        }

    # 4. P1.4 Intelligent Audio V2 hook passed into post_audio.mix_commercial_audio
    v2_audio_cfg = feature_dict(v2_cfg, "audio")
    if v2_audio_cfg.get("enabled", True):
        post_cfg["v2_audio"] = v2_audio_cfg

    # 5. P2.1 Auto cover selection & typography
    cover_cfg_eff = deepcopy(v2_cfg)
    if variant.get("title"):
        c_obj = feature_dict(cover_cfg_eff, "cover")
        c_obj["title"] = variant["title"]
        if variant.get("subtitle"):
            c_obj["subtitle"] = variant["subtitle"]
        cover_cfg_eff["cover"] = c_obj
    cover_meta = generate_auto_cover(
        cover_candidates,
        variant_dir,
        width=variant["width"],
        height=variant["height"],
        project_name=name if variant["is_primary"] else f"{name} ({variant['name']})",
        v2_cfg=cover_cfg_eff,
    )

    return v_edl, {
        "name": variant["name"],
        "is_primary": variant["is_primary"],
        "out_dir": str(variant_dir.resolve()),
        "aspect_ratio": variant["aspect_ratio"],
        "width": variant["width"],
        "height": variant["height"],
        "reframe": reframe_reports,
        "graphics": graphics_meta,
        "captions_packaging": {
            "template": captions_pkg["template"],
            "subtitle_style": captions_pkg["subtitle_style"],
            "max_chars_per_line": captions_pkg["max_chars_per_line"],
            "cue_count": captions_pkg["cue_count"],
            "highlighted_cue_count": captions_pkg["highlighted_cue_count"],
            "safe_zone": captions_pkg["safe_zone"],
        },
        "cover": cover_meta,
    }


def _deliver_single_variant(
    timeline: Path,
    variant_edl: dict[str, Any],
    variant_dir: Path,
    *,
    name: str,
    sources: dict[str, str],
    asr: bool,
    strict: bool,
    baseline: Path | None,
    variant_meta: dict[str, Any],
    shared: dict[str, Any],
) -> dict[str, Any]:
    """Render one full variant (master, clean, SRT/ASS, 4 stems, edit_ir, NLE, QC, delivery.json)."""
    hooks = deepcopy(shared.get("hook_report"))
    post_edit.conform(timeline, variant_dir, name=name, profile="pro", prepared_edl=variant_edl, hook_report=hooks)
    ir = variant_dir / f"{name}.edit_ir.json"
    ir_doc = json.loads(ir.read_text(encoding="utf-8-sig"))

    # Write accepted-only ASC CDL from V2 P0.1/P0.4 decisions (identity for rolled-back clips)
    # before NLE export so Resolve Finish Pack & OTIO inherit exact V2 grading metadata.
    color_ana = shared.get("color_analysis") or {}
    if color_ana.get("enabled") and color_ana.get("clips"):
        identity_cdl = {"slope": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "saturation": 1.0}
        clip_rep_by_id = {c["id"]: c for c in shared.get("clips") or []}
        cdl_clips = []
        for c_row in color_ana["clips"]:
            rep = clip_rep_by_id.get(c_row["id"], {})
            use_cdl = c_row["cdl"] if (rep.get("applied") and not rep.get("rolled_back") and c_row.get("applied")) else identity_cdl
            cdl_clips.append({**c_row, "cdl": use_cdl})
        cdl_out = variant_dir / f"{name}.cdl"
        post_color.write_asc_cdl({**color_ana, "clips": cdl_clips}, cdl_out)
        ir_doc["cdl_path"] = str(cdl_out.resolve())
        cdl_by_id = {c["id"]: c["cdl"] for c in cdl_clips}
        for ir_c in ir_doc.get("clips") or []:
            if ir_c.get("id") in cdl_by_id:
                ir_c["cdl"] = cdl_by_id[ir_c["id"]]
        write_json(ir, ir_doc)

    nle_dir = variant_dir / "NLE"
    nle_result = post_nle.export_all(ir, nle_dir, validate=True)
    write_json(variant_dir / "nle_validation.json", nle_result)
    qc = post_qa.run_delivery_qa(
        ir,
        variant_dir / "QC",
        nle_dir=nle_dir,
        baseline_path=baseline if variant_meta["is_primary"] else None,
        run_asr=asr,
        strict=strict,
    )
    changed = [path for path, digest in sources.items() if file_sha256(Path(path)) != digest]
    sz_ok = bool(variant_meta["captions_packaging"]["safe_zone"]["ok"])
    ok = bool(qc["ok"] and nle_result["validation"]["ok"] and sz_ok and not changed)

    audio_v2_report = ir_doc.get("v2_audio")

    summary = {
        "ok": ok,
        "v2": True,
        "variant": variant_meta["name"],
        "aspect_ratio": variant_meta["aspect_ratio"],
        "width": variant_meta["width"],
        "height": variant_meta["height"],
        "project_name": name,
        "edit_ir": ir.name,
        "qc": "QC/qc_report.json",
        "nle": "nle_validation.json",
        "cover": Path(variant_meta["cover"]["cover_path"]).name if variant_meta["cover"].get("applied") else None,
        "subtitle_safe_zone_ok": sz_ok,
        "sources": sources,
        "changed_sources": changed,
        "master_sha256": file_sha256(variant_dir / f"{name}.mp4"),
        "clean_sha256": file_sha256(variant_dir / f"{name}-clean.mp4"),
        "qc_errors": qc["errors"],
        "qc_warnings": qc["warnings"],
        "nle_errors": nle_result["validation"]["errors"],
    }
    if hooks is not None:
        post_hooks.save(hooks, variant_dir)
        summary["drama_hooks"] = "QC/drama-hooks.json"
    if not variant_meta["is_primary"]:
        write_json(variant_dir / "delivery.json", summary)
    return {
        **variant_meta,
        "delivery": summary,
        "audio_v2": audio_v2_report,
        "ok": ok,
    }


def deliver_v2(
    timeline: Path,
    out_dir: Path,
    *,
    name: str = "Film",
    v2_cfg: dict[str, Any] | None = None,
    cli_v2: bool = False,
    check: bool = False,
    test: bool = False,
    strict: bool = False,
    asr: bool = False,
    baseline: Path | None = None,
) -> bool:
    """Execute Shared Intelligent Post V2 delivery (primary + all requested variants)."""
    t0 = time.perf_counter()
    timeline = Path(timeline).resolve(strict=True)
    out_dir = Path(out_dir).resolve()
    post_edit._validate_stem_name(name)

    edl = prepare(timeline)
    eff_v2 = v2_cfg if v2_cfg is not None else normalize_v2_config(edl.get("v2"), cli_enabled=cli_v2)
    if eff_v2 is None:
        raise ValueError("V2 configuration is disabled")

    hooks = post_hooks.prepare(edl, eff_v2)
    edl = post_hooks.media_edl(edl)
    if check or test:
        post_hooks.preview(hooks)
    origins = [clip["origin"] for clip in edl["clips"]]
    sources = {
        item["path"]: item["sha256"]
        for origin in origins
        for item in (origin, origin.get("video_override"))
        if item
    }
    print("V2 Sources:", ", ".join(f"{c['id']}={c['origin']['engine']}" for c in edl["clips"]))

    if check:
        chk = check_v2_plan(timeline, edl, eff_v2, name=name)
        print(
            f"V2 CHECK OK  clips={chk['clip_count']}  total_frames={chk['total_frames']}  "
            f"variants={[v['name'] + '(' + v['aspect_ratio'] + ')' for v in chk['variants']]}"
        )
        return True

    if test:
        variants = resolve_variant_specs(edl, eff_v2)
        for var in variants:
            v_edl = deepcopy(edl)
            v_edl["aspect_ratio"] = var["aspect_ratio"]
            v_edl["width"] = var["width"]
            v_edl["height"] = var["height"]
            if var.get("subtitle_style"):
                v_edl.setdefault("post", {})["subtitle_style"] = var["subtitle_style"]
            post_edit.conform(timeline, out_dir, name=name, profile="pro", test=True, prepared_edl=v_edl)
        print(f"V2 CPU test OK  variants={len(variants)}")
        return True

    # Strictly refuse silent overwrite of existing delivery directory
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    # Pre-check static plan BEFORE creating out_dir
    check_v2_plan(timeline, edl, eff_v2, name=name)

    ff, fp = get_ffmpeg_bins()
    if not (ff and fp):
        raise RuntimeError(
            "Configured ffmpeg/ffprobe binaries are unavailable or unreadable in this environment. "
            "Verify config/paths.local.json or PATH."
        )

    out_dir.mkdir(parents=True, exist_ok=False)
    v2_media_dir = out_dir / "v2_media"
    v2_evidence_dir = out_dir / "v2_evidence"
    v2_media_dir.mkdir(parents=True, exist_ok=True)
    v2_evidence_dir.mkdir(parents=True, exist_ok=True)

    # Single shared analysis + per-clip processing pass
    shared = run_shared_v2_analysis_and_clip_pipeline(
        edl,
        eff_v2,
        base_dir=timeline.parent,
        work_media_dir=v2_media_dir,
        evidence_dir=v2_evidence_dir,
        persist_media=True,
        hook_report=hooks,
    )
    shared["hook_report"] = hooks

    variants = resolve_variant_specs(shared["edl"], eff_v2)
    variant_results: list[dict[str, Any]] = []
    primary_res: dict[str, Any] | None = None

    for var in variants:
        var_dir = out_dir if var["is_primary"] else (out_dir / "variants" / var["name"])
        var_dir.mkdir(parents=True, exist_ok=True)
        var_edl, var_meta = _build_variant_edl_and_assets(
            shared["edl"],
            var,
            shared,
            eff_v2,
            variant_dir=var_dir,
            name=name,
        )
        res = _deliver_single_variant(
            timeline,
            var_edl,
            var_dir,
            name=name,
            sources=sources,
            asr=asr,
            strict=strict,
            baseline=baseline,
            variant_meta=var_meta,
            shared=shared,
        )
        variant_results.append(res)
        if var["is_primary"]:
            primary_res = res

    assert primary_res is not None
    changed_final = [path for path, digest in sources.items() if file_sha256(Path(path)) != digest]
    all_ok = bool(all(v["ok"] for v in variant_results) and not changed_final)

    v2_report = {
        "schema_version": "post_v2_report.v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "ok": all_ok,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "analysis_elapsed_s": shared["elapsed_s"],
        "project_name": name,
        "timeline": str(timeline),
        "v2_config": eff_v2,
        "human_review_required": True,
        "sources": sources,
        "changed_sources": changed_final,
        "clips": shared["clips"],
        "color_scenes": shared["color_analysis"].get("scenes"),
        "captions": shared["captions"],
        "rhythm": shared["rhythm"],
        "audio_v2": primary_res.get("audio_v2"),
        "variants": variant_results,
        "evidence_dir": str(v2_evidence_dir.resolve()),
    }
    write_json(out_dir / "v2_report.json", v2_report)

    # Top-level delivery.json covering primary AND all requested variants
    top_summary = {
        **primary_res["delivery"],
        "ok": all_ok,
        "v2": True,
        "v2_report": "v2_report.json",
        "v2_evidence_dir": "v2_evidence",
        "changed_sources": changed_final,
        "variants": {
            v["name"]: {
                "ok": v["ok"],
                "aspect_ratio": v["aspect_ratio"],
                "width": v["width"],
                "height": v["height"],
                "dir": "." if v["is_primary"] else f"variants/{v['name']}",
                "master_sha256": v["delivery"]["master_sha256"],
                "subtitle_safe_zone_ok": v["delivery"]["subtitle_safe_zone_ok"],
            }
            for v in variant_results
        },
    }
    write_json(out_dir / "delivery.json", top_summary)

    for v in variant_results:
        for w in v["delivery"]["qc_warnings"]:
            print(f"WARN [{v['name']}]:", w)
        for e in v["delivery"]["qc_errors"] + v["delivery"]["nle_errors"]:
            print(f"ERROR [{v['name']}]:", e)
    print("V2 Delivery", "PASS" if all_ok else "FAIL", out_dir / "delivery.json")
    return all_ok
