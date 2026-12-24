"""Comprehensive CPU-only unit and real-media integration tests for Shared Intelligent Post V2 (P0/P1/P2).

Tests execute strictly on CPU with offline local models (no network, no GPU, no installs).
Covers:
  - Config normalization, legacy backward-compatibility, CLI flags, --check read-only
  - P0.1 Cross-model quality/color/sharpness/noise matching & cross-scene isolation
  - P0.2 YuNet/SFace face tracking, Drama Studio risk flags, frequency-separated local skin correction, skip guards
  - P0.3 Local CPU SenseVoice + Faster-Whisper subtitle generation, conservative alignment, provenance & frame mapping
  - P0.4 Per-clip review loop: BOTH a real accepted correction AND a real rolled-back degradation + retake flag
  - P1.1 Rhythm analysis reusing vibe-video-pipeline, suggest mode, safe apply mode protecting dialogue & total_frames
  - P1.2 Temporal deflicker, motion-compensated denoise, bounded stabilization (zero black borders) & pan preservation
  - P1.3 Mask tracking + linear-light compositing + Telea small repair + Flow hybrid BT.709 pre-conform + oversized rollback
  - P1.4 Intelligent 48 kHz audio post (denoise, de-ess, scene consistency EQ, spatial pan/reverb, CPU HDemucs, rollback)
  - P2.1 Packaging templates, dynamic Chinese line wrapping, keyword highlight ASS, shared clean/burn overlays & auto cover
  - P2.2 Face-guided smooth reframing, multi-face wide-safe fallback, multi-variant batch & NLE round-trip validation
  - Full FFmpeg end-to-end post_delivery.py --v2 delivery (automatically runs when host ffmpeg/ffprobe are accessible)
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image, ImageDraw

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import post_color
import post_delivery
import post_edit
import post_nle
import post_v2
import post_v2_audio
import post_v2_captions
import post_v2_color
import post_v2_faces
import post_v2_graphics
import post_v2_masks
import post_v2_media
import post_v2_reframe
import post_v2_review
import post_v2_rhythm
import post_v2_temporal

SAMPLE_H3 = ROOT / "samples" / "pass2-latent-refine-native-av.mp4"
FF_BIN, FP_BIN = post_v2_media.get_ffmpeg_bins()
HAS_FFMPEG_CLI = bool(FF_BIN and FP_BIN)


def _make_pyav_clip(
    out_path: Path,
    frames_rgb: list[np.ndarray],
    *,
    fps: int = 24,
    audio_pcm: np.ndarray | None = None,
    sample_rate: int = 48000,
    color_space_code: int = 1,
    color_trc_code: int = 1,
    color_range_code: int = 1,
) -> Path:
    """Create a real H.264 MP4 via PyAV (optionally simulating Flow smpte170m/sRGB hybrid tags)."""
    h, w = frames_rgb[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_path), "w", options={"movflags": "+faststart"}) as container:
        vs = container.add_stream("libx264", rate=fps)
        vs.width = w
        vs.height = h
        vs.pix_fmt = "yuv420p"
        vs.time_base = Fraction(1, fps)
        vs.options = {"crf": "12", "preset": "ultrafast", "threads": "2"}
        vs.codec_context.color_primaries = 1
        vs.codec_context.color_trc = color_trc_code
        vs.codec_context.colorspace = color_space_code
        vs.codec_context.color_range = color_range_code

        au = None
        if audio_pcm is not None and len(audio_pcm) > 0:
            au = container.add_stream("aac", rate=sample_rate, layout="stereo")
            au.bit_rate = 192000

        for idx, arr in enumerate(frames_rgb):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr, dtype=np.uint8), format="rgb24")
            vf = vf.reformat(
                format="yuv420p",
                src_colorspace=1,
                dst_colorspace=color_space_code,
                src_color_range=2,
                dst_color_range=color_range_code,
            )
            vf.pts = idx
            vf.time_base = Fraction(1, fps)
            for pkt in vs.encode(vf):
                container.mux(pkt)
        for pkt in vs.encode(None):
            container.mux(pkt)

        if au is not None and audio_pcm is not None:
            pcm = np.asarray(audio_pcm, dtype=np.float32)
            if pcm.ndim == 1:
                pcm = np.column_stack([pcm, pcm])
            target = round(len(frames_rgb) * sample_rate / fps)
            if len(pcm) < target:
                pcm = np.pad(pcm, ((0, target - len(pcm)), (0, 0)))
            else:
                pcm = pcm[:target]
            planar = np.ascontiguousarray(pcm.T, dtype=np.float32)
            pts = 0
            for off in range(0, planar.shape[1], 1024):
                chunk = planar[:, off:off + 1024]
                af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                af.sample_rate = sample_rate
                af.pts = pts
                af.time_base = Fraction(1, sample_rate)
                pts += chunk.shape[1]
                for pkt in au.encode(af):
                    container.mux(pkt)
            for pkt in au.encode(None):
                container.mux(pkt)
    return out_path


def _textured_scene_frame(
    w: int,
    h: int,
    *,
    base_rgb: tuple[float, float, float],
    shadow_floor: float = 0.04,
    seed: int = 1,
    noise_amp: float = 0.01,
    dx: int = 0,
    dy: int = 0,
) -> np.ndarray:
    """Create a rich textured RGB24 frame with edges, midtones, shadows, and highlights."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((h, w), dtype=np.float32)
    xx_s = xx - dx
    yy_s = yy - dy
    # Checker + circular shapes give sharp reliable corners for optical flow & sharpness measurement
    pat = 0.08 * np.sin(xx_s * 0.22) * np.cos(yy_s * 0.22)
    rings = 0.07 * np.sin(np.hypot(xx_s - w * 0.5, yy_s - h * 0.5) * 0.18)
    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[..., c] = base_rgb[c] + pat + rings
    # Top bright highlight strip & bottom dark shadow band
    arr[: max(2, h // 8), :, :] = np.clip(np.array(base_rgb, dtype=np.float32) * 1.45, 0.0, 0.90)
    arr[h - max(2, h // 7):, :, :] = shadow_floor
    if noise_amp > 0:
        arr += rng.normal(0.0, noise_amp, size=arr.shape).astype(np.float32)
    return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


class TestV2ConfigAndContract(unittest.TestCase):
    def test_v2_config_normalization_and_validation(self):
        # Legacy default: disabled when neither JSON "v2" nor --v2 is set
        self.assertIsNone(post_v2_media.normalize_v2_config(None, cli_enabled=False))
        self.assertIsNone(post_v2_media.normalize_v2_config(False, cli_enabled=False))
        self.assertIsNone(post_v2_media.normalize_v2_config({"enabled": False}, cli_enabled=False))

        # Enabled via CLI or JSON dict
        cfg = post_v2_media.normalize_v2_config(None, cli_enabled=True)
        self.assertIsNotNone(cfg)
        self.assertTrue(cfg["match"])
        self.assertEqual(cfg["captions"], "align")
        self.assertEqual(cfg["rhythm"], "suggest")

        # Independent feature disable
        cfg2 = post_v2_media.normalize_v2_config(
            {"match": False, "faces": False, "captions": "off", "rhythm": "off", "variants": [{"name": "vert", "aspect_ratio": "9:16", "width": 720}]}
        )
        self.assertFalse(post_v2_media.feature_enabled(cfg2, "match"))
        self.assertFalse(post_v2_media.feature_enabled(cfg2, "faces"))
        self.assertFalse(post_v2_media.feature_enabled(cfg2, "captions"))
        self.assertFalse(post_v2_media.feature_enabled(cfg2, "rhythm"))
        self.assertTrue(post_v2_media.feature_enabled(cfg2, "cover"))

        # Reject invalid modes and reserved/duplicate variant names
        with self.assertRaises(ValueError):
            post_v2_media.normalize_v2_config({"captions": "bogus"})
        with self.assertRaises(ValueError):
            post_v2_media.normalize_v2_config({"rhythm": "bogus"})
        with self.assertRaises(ValueError):
            post_v2_media.normalize_v2_config({"variants": [{"name": "primary", "aspect_ratio": "9:16"}]})
        with self.assertRaises(ValueError):
            post_v2_media.normalize_v2_config({"variants": [{"name": "v1"}, {"name": "V1"}]})

    def test_legacy_delivery_does_not_invoke_v2(self):
        with TemporaryDirectory() as tmp:
            td = Path(tmp)
            tl = td / "legacy.json"
            tl.write_text(json.dumps({"clips": []}), encoding="utf-8")
            with patch.object(post_delivery, "prepare", side_effect=ValueError("legacy_path_reached")) as prep:
                with patch("post_v2.deliver_v2") as v2_call:
                    with self.assertRaisesRegex(ValueError, "legacy_path_reached"):
                        post_delivery.deliver(tl, td / "out", check=True, v2=False)
                    v2_call.assert_not_called()
                    prep.assert_called_once()


class TestP0Modules(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_p0_1_cross_model_scene_match_and_no_cross_scene_leak(self):
        # Scene A: H3 hero clip (warm balanced) + Flow milky/cool clip (smpte170m + sRGB tags)
        # Scene B: Distinct dark blue night exterior (must NOT be forced to match Scene A!)
        f_h3 = [_textured_scene_frame(192, 112, base_rgb=(0.50, 0.44, 0.36), shadow_floor=0.04, seed=10 + i) for i in range(12)]
        f_flow = [_textured_scene_frame(192, 112, base_rgb=(0.30, 0.36, 0.44), shadow_floor=0.14, seed=30 + i, noise_amp=0.03) for i in range(12)]
        f_scb = [_textured_scene_frame(192, 112, base_rgb=(0.14, 0.19, 0.34), shadow_floor=0.025, seed=50 + i) for i in range(12)]

        p_h3 = _make_pyav_clip(self.root / "h3_a.mp4", f_h3, color_space_code=1, color_trc_code=1)
        p_flow = _make_pyav_clip(self.root / "flow_a.mp4", f_flow, color_space_code=6, color_trc_code=13)  # Flow hybrid!
        p_scb = _make_pyav_clip(self.root / "h3_b.mp4", f_scb, color_space_code=1, color_trc_code=1)

        clips = [
            {"id": "A01", "engine": "h3", "scene_id": "SC_A", "is_hero": True, "src": str(p_h3), "in": 0.0, "out": 0.5, "frames": 12},
            {"id": "A02", "engine": "flow", "scene_id": "SC_A", "src": str(p_flow), "in": 0.0, "out": 0.5, "frames": 12},
            {"id": "B01", "engine": "h3", "scene_id": "SC_B", "src": str(p_scb), "in": 0.0, "out": 0.5, "frames": 12},
        ]
        res = post_v2_color.analyze_cross_model_match(clips, {"match": True}, sample_count=5)
        self.assertTrue(res["enabled"])
        self.assertTrue(res["cross_scene_equalization_forbidden"])
        self.assertTrue(res["scenes"]["SC_A"]["cross_model_scene"])
        self.assertFalse(res["scenes"]["SC_B"]["cross_model_scene"])

        # Same-scene variance shrinks meaningfully (medY & R/B converge toward SC_A hero within bounded CDL)
        sc_a = res["scenes"]["SC_A"]
        self.assertLess(sc_a["variance_after"]["medY_span"], sc_a["variance_before"]["medY_span"] * 0.65)
        self.assertLess(sc_a["variance_after"]["rb_span"], sc_a["variance_before"]["rb_span"] * 0.78)

        # Flow hybrid clip recognized and converted ONCE
        c_flow = res["by_id"]["A02"]
        self.assertTrue(c_flow["applied"])
        self.assertTrue(c_flow["single_color_conversion"])
        self.assertEqual(c_flow["source_color"]["space"], "smpte170m")
        self.assertEqual(c_flow["source_color"]["transfer"], "iec61966-2-1")

        # Scene B preserves its dark blue artistic look (NOT dragged up to Scene A's warm brightness!)
        c_scb = res["by_id"]["B01"]
        self.assertLess(abs(c_scb["stats_after"]["medY"] - c_scb["stats_before"]["medY"]), 0.03)
        self.assertLess(c_scb["stats_after"]["rb_ratio"], 0.75)

    def test_p0_2_real_sample_yunet_sface_and_local_feathered_skin_correction(self):
        self.assertTrue(SAMPLE_H3.is_file(), f"Missing real sample: {SAMPLE_H3}")
        frames, _ = post_v2_media.decode_clip_rgb_frames(SAMPLE_H3, in_s=0.0, out_s=0.75, target_frames=18, fps=24)
        engine = post_v2_faces.LocalFaceEngine(score_threshold=0.62)

        # 1. Real H3 clip face tracking & Drama Studio diagnostics
        fa_real = post_v2_faces.analyze_clip_faces(frames, engine=engine, sample_stride=3)
        self.assertGreater(fa_real["face_detected_ratio"], 0.8)
        self.assertGreater(fa_real["mean_confidence"], 0.75)
        self.assertIn(fa_real["measured_shot_scale"], ("ECU", "CU", "MCU", "MS", "WS"))
        self.assertIsNotNone(fa_real["eyeline_y_median"])
        self.assertIsNotNone(fa_real["intra_shot_sface_min"])
        self.assertGreater(fa_real["intra_shot_sface_min"], 0.55)

        # 2. Controlled dark-face single-subject clip -> local feathered skin lift preserving HF texture!
        # Crop left half around primary driver face & darken slightly so correction triggers cleanly
        h, w = frames[0].shape[:2]
        single_dark = [np.rint(f[:, : int(w * 0.68)].astype(np.float32) * 0.68).astype(np.uint8) for f in frames[:8]]
        fa_dark = post_v2_faces.analyze_clip_faces(single_dark, engine=engine, sample_stride=2)
        self.assertTrue(fa_dark["eligible_for_correction"], f"Ineligible: {fa_dark.get('ineligible_reason')}")
        corrected, info = post_v2_faces.apply_face_correction_to_frames(
            single_dark, fa_dark, target_luma=0.45, v2_cfg={"faces": True}, engine=engine
        )
        self.assertTrue(info["applied"], info)
        self.assertTrue(info["no_face_repainting"])
        self.assertGreater(info["face_luma_after"], info["face_luma_before"] + 0.008)
        self.assertGreater(info["skin_hf_retention_ratio"], 0.85)
        if info["face_sface_before_after_cosine"] is not None:
            self.assertGreater(info["face_sface_before_after_cosine"], 0.90)

        # 3. Guardrail: competing multi-face (two identical side-by-side faces) MUST skip blind edit!
        duo = [np.hstack([f[:, 260:820], f[:, 260:820]]) for f in frames[:4]]
        fa_duo = post_v2_faces.analyze_clip_faces(duo, engine=engine, sample_stride=1)
        self.assertFalse(fa_duo["eligible_for_correction"])
        self.assertEqual(fa_duo["ineligible_reason"], "multi_face_ambiguous")
        _, skip_info = post_v2_faces.apply_face_correction_to_frames(duo, fa_duo, v2_cfg={"faces": True})
        self.assertFalse(skip_info["applied"])
        self.assertEqual(skip_info["skipped_reason"], "multi_face_ambiguous")

    def test_p0_3_real_asr_captions_generation_alignment_and_frame_mapping(self):
        self.assertTrue(SAMPLE_H3.is_file())
        hub = post_v2_captions.LocalAsrHub(whisper_model="small", use_sensevoice=True, use_whisper=True)

        # Case A: Missing subtitles generated from REAL SenseVoice/Whisper timestamps
        edl_gen = {
            "total_frames": 124,
            "clips": [{"id": "H01", "src": str(SAMPLE_H3), "in": 0.0, "out": 124 / 24.0, "frames": 124, "subs": []}],
        }
        rep_gen = post_v2_captions.process_captions_v2(edl_gen, {"captions": "align"}, title_frames=24, asr_hub=hub)
        self.assertTrue(rep_gen["applied"])
        c0 = rep_gen["clips"][0]
        self.assertTrue(c0["has_speech"])
        self.assertIn(c0["timestamp_source"], ("asr_whisper_word", "asr_sensevoice_token"))
        gen_subs = rep_gen["updated_clip_subs"][0]
        self.assertGreaterEqual(len(gen_subs), 1)
        joined = "".join(s[2] for s in gen_subs)
        self.assertIn("雨", joined)
        # Timeline projection must include title_frames=24 offset
        self.assertGreaterEqual(c0["timeline_projection"][0]["timeline_frames"][0], 24 + 45)

        # Case B: Conservative alignment preserves exact user wording while shifting mistimed cue
        manual_line = "雨这么大，今晚就别走了，我送你回去。"
        edl_align = {
            "total_frames": 124,
            "clips": [{
                "id": "H01", "src": str(SAMPLE_H3), "in": 0.0, "out": 124 / 24.0, "frames": 124,
                "subs": [[2.00, 4.50, manual_line]],
            }],
        }
        rep_al = post_v2_captions.process_captions_v2(edl_align, {"captions": "align"}, title_frames=0, asr_hub=hub)
        aligned_sub = rep_al["updated_clip_subs"][0][0]
        self.assertEqual(aligned_sub[2], manual_line)  # User dialogue wording strictly protected!
        self.assertGreater(aligned_sub[0], 2.15)       # Shifted conservatively toward real 2.30s onset
        self.assertGreater(aligned_sub[1], 4.65)       # Protected sentence tail!
        self.assertIn(rep_al["clips"][0]["cues"][0]["timestamp_source"], ("manual_aligned_whisper", "manual_aligned_sensevoice"))

        # Case C: captions: "off" skips ASR entirely
        rep_off = post_v2_captions.process_captions_v2(edl_align, {"captions": "off"}, asr_hub=hub)
        self.assertFalse(rep_off["enabled"])
        self.assertEqual(rep_off["updated_clip_subs"][0][0][0], 2.00)

        # Case D: Source-sec <-> timeline-frame mapping handles trim, speed != 1.0, and xfade offset
        f_proj = post_v2_captions.source_sec_to_timeline_frame(
            2.5, in_s=1.0, out_s=4.0, clip_tl_in_frame=36, clip_frames=36
        )  # 2x speed: midpoint 2.5s maps to 36 + 18 = 54
        self.assertEqual(f_proj, 54)

    def test_p0_4_review_loop_accepts_good_fix_and_rolls_back_bad_candidate(self):
        # 1. ACCEPTED case: milky dark clip corrected cleanly toward scene target
        raw_frames = [_textured_scene_frame(192, 112, base_rgb=(0.30, 0.34, 0.40), shadow_floor=0.14, seed=i) for i in range(8)]
        target = {"p05": 0.045, "medY": 0.44, "rgb_p50": [0.46, 0.44, 0.42], "rb_ratio": 1.095, "gb_ratio": 1.048}
        good_cdl = post_color._solve_clip_cdl(post_v2_color.aggregate_quality_stats(raw_frames), target)
        good_plan = {"applied": True, "cdl": good_cdl, "sharpness_delta": 0.0, "denoise_strength": 0.0}
        good_cand = [post_v2_color.apply_color_and_texture_to_frame(f, good_plan) for f in raw_frames]

        rev_ok = post_v2_review.evaluate_clip_candidate(
            "GOOD_01", raw_frames, good_cand, scene_target=target, stages_applied=["color_match"]
        )
        self.assertEqual(rev_ok["decision"], "accepted")
        self.assertTrue(rev_ok["applied"])
        self.assertFalse(rev_ok["rolled_back"])
        self.assertTrue(rev_ok["improvements"])
        png_ok = post_v2_review.render_clip_review_image(self.root / "good_review.png", "GOOD_01", raw_frames[0], good_cand[0], rev_ok)
        self.assertTrue(png_ok.is_file())

        # 2. REJECTED / ROLLED BACK case: corrupted blown-out & over-blurred candidate MUST be rolled back!
        bad_cand = [np.full_like(f, 250) for f in raw_frames]
        rev_bad = post_v2_review.evaluate_clip_candidate(
            "BAD_01", raw_frames, bad_cand, scene_target=target, stages_applied=["color_match"]
        )
        self.assertEqual(rev_bad["decision"], "rolled_back")
        self.assertFalse(rev_bad["applied"])
        self.assertTrue(rev_bad["rolled_back"])
        self.assertTrue(rev_bad["rollback_reasons"])
        png_bad = post_v2_review.render_clip_review_image(self.root / "bad_review.png", "BAD_01", raw_frames[0], bad_cand[0], rev_bad)
        self.assertTrue(png_bad.is_file())

        # 3. Retake flag on severely blown-out raw footage
        blown_raw = [np.full((80, 128, 3), 248, dtype=np.uint8) for _ in range(6)]
        rev_retake = post_v2_review.evaluate_clip_candidate("BLOWN_01", blown_raw, blown_raw, stages_applied=[])
        self.assertTrue(rev_retake["needs_retake"])


class TestP1Modules(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_p1_1_rhythm_reuses_vibe_music_analysis_and_safe_apply_protects_dialogue(self):
        # Generate a crisp 120 BPM (0.5 s period) kick-pulse stereo WAV (8 seconds)
        sr = 48000
        dur_s = 8.0
        n = int(dur_s * sr)
        t = np.arange(n, dtype=np.float64) / sr
        sig = np.zeros(n, dtype=np.float64)
        for beat_i in range(16):
            pos = int(beat_i * 0.5 * sr)
            plen = int(0.06 * sr)
            if pos + plen < n:
                tb = np.arange(plen) / sr
                amp = 0.55 if (beat_i % 4 == 0) else 0.32
                sig[pos:pos + plen] += amp * np.sin(2 * np.pi * 80.0 * tb) * np.exp(-tb * 40.0)
        bgm_wav = post_v2_media.write_wav_24bit_pyav(self.root / "beat120.wav", np.column_stack([sig, sig]), sr)

        grid = post_v2_rhythm.analyze_music_grid(bgm_wav)
        self.assertTrue(grid["reused_vibe_module"])
        self.assertAlmostEqual(grid["bpm"], 120.0, delta=2.0)
        self.assertGreaterEqual(len(grid["beats_s"]), 12)
        self.assertGreaterEqual(len(grid["downbeats_s"]), 3)

        # Build 3-clip EDL: Cut 1 at 1.9167s (46f -> +2f to 2.0s beat, NO speech -> SAFE to snap!)
        # Cut 2 at 4.125s (99f -> -3f to 4.0s beat would chop C2 speech tail at out-0.04s -> PROTECTED!)
        f_clip = [_textured_scene_frame(128, 80, base_rgb=(0.4, 0.4, 0.4), seed=i) for i in range(96)]
        c_mp4 = _make_pyav_clip(self.root / "clip.mp4", f_clip)
        edl = {
            "total_frames": 144,
            "post": {"bgm": str(bgm_wav)},
            "clips": [
                {"id": "C1", "scene_id": "S1", "src": str(c_mp4), "in": 0.5, "out": 0.5 + 46 / 24.0, "frames": 46, "subs": []},
                {"id": "C2", "scene_id": "S2", "src": str(c_mp4), "in": 0.5, "out": 0.5 + 53 / 24.0, "frames": 53, "subs": [[1.8, 2.66, "不能切断这句对白"]]},
                {"id": "C3", "scene_id": "S2", "src": str(c_mp4), "in": 0.5, "out": 0.5 + 45 / 24.0, "frames": 45, "subs": []},
            ],
        }
        # Suggest mode (default): zero changes
        rep_sug = post_v2_rhythm.analyze_and_apply_rhythm(edl, {"rhythm": "suggest"}, base_dir=self.root)
        self.assertFalse(rep_sug["applied"])
        self.assertEqual(len(rep_sug["suggestions"]), 2)
        self.assertEqual(rep_sug["edl"]["clips"][0]["frames"], 46)

        # Apply mode: snaps Cut 1 safely while preserving exact total_frames=144 & protecting Cut 2 dialogue!
        rep_app = post_v2_rhythm.analyze_and_apply_rhythm(
            edl, {"rhythm": {"mode": "apply", "pacing": "commercial"}}, base_dir=self.root
        )
        self.assertTrue(rep_app["total_frames_preserved"])
        self.assertEqual(sum(c["frames"] for c in rep_app["edl"]["clips"]), 144)
        self.assertTrue(rep_app["suggestions"][0]["applied"])
        self.assertFalse(rep_app["suggestions"][1]["applied"])
        self.assertEqual(rep_app["suggestions"][1]["skipped_reason"], "speech_tail_protected")

    def test_p1_2_temporal_deflicker_denoise_stabilize_and_pan_preservation(self):
        # 1. Flickering + jittery handheld clip
        base_f = _textured_scene_frame(240, 144, base_rgb=(0.45, 0.45, 0.45), seed=7, noise_amp=0.0)
        flicker_jitter: list[np.ndarray] = []
        rng = np.random.default_rng(123)
        for i in range(18):
            gain = 1.0 + (0.04 if i % 2 == 0 else -0.04)
            dx = 4 if i % 2 == 0 else -4
            dy = 3 if (i % 3 == 0) else -2
            f = _textured_scene_frame(240, 144, base_rgb=(0.45 * gain, 0.45 * gain, 0.45 * gain), seed=7, noise_amp=0.025, dx=dx, dy=dy)
            # Keep texture consistent while shifting only camera jitter + subtle random frame noise
            f_noise = np.clip(f.astype(np.float32) + rng.normal(0, 4.0, f.shape), 0, 255).astype(np.uint8)
            flicker_jitter.append(f_noise)

        out_frames, info = post_v2_temporal.process_clip_temporal(
            flicker_jitter,
            {"temporal": {"enabled": True, "deflicker": True, "denoise": {"force": True, "strength": 0.24}, "stabilize": True, "max_crop_ratio": 0.08}},
            noise_sigma=0.02,
        )
        self.assertTrue(info["applied"])
        self.assertTrue(info["deflicker"]["applied"])
        self.assertLess(info["deflicker"]["flicker_after"], info["deflicker"]["flicker_before"])
        self.assertTrue(info["stabilize"]["applied"])
        self.assertLess(info["stabilize"]["jitter_after_px"], info["stabilize"]["jitter_before_px"])
        self.assertLessEqual(info["crop_ratio"], 0.085)
        # Zero black borders introduced by stabilization
        for f in out_frames:
            self.assertGreater(float(f[0, :, :].mean()), 15.0)
            self.assertGreater(float(f[:, 0, :].mean()), 15.0)

        # 2. Intentional smooth pan classification preserved
        pan_frames = [_textured_scene_frame(240, 144, base_rgb=(0.45, 0.45, 0.45), seed=9, noise_amp=0.0, dx=i * 3, dy=0) for i in range(12)]
        pan_motion = post_v2_temporal.estimate_clip_motion(pan_frames)
        self.assertEqual(pan_motion["motion_class"], "pan")
        self.assertGreater(abs(pan_motion["net_pan_px"]), 18.0)

    def test_p1_3_masks_flow_bt709_preconform_track_composite_and_repair_guard(self):
        # Moving bright square on neutral background, tagged with Flow hybrid color space
        frames = []
        for i in range(8):
            arr = np.full((96, 144, 3), 110, dtype=np.uint8)
            x0 = 24 + i * 4
            arr[30:56, x0:x0 + 26] = (210, 175, 140)
            frames.append(arr)

        # Anchor polygon around moving box at frame 0 + glow layer using $tracked_masks + small Telea inpaint
        repair_mask = Image.new("L", (144, 96), 0)
        ImageDraw.Draw(repair_mask).rectangle([96, 36, 102, 42], fill=255)
        rep_mask_path = self.root / "dot_mask.png"
        repair_mask.save(rep_mask_path)

        clip = {
            "id": "M01",
            "masks": {
                "anchors": {"anchors": [{"frame": 0, "polygon": [[24, 30], [50, 30], [50, 56], [24, 56]]}]},
                "layers": {
                    "layers": [
                        {"type": "glow", "mask": "$tracked_masks", "color": "#47baff", "opacity": 0.6},
                        {"type": "inpaint", "mask": str(rep_mask_path), "radius_px": 3, "feather_px": 1, "max_area_ratio": 0.025},
                    ]
                },
            },
        }
        out_frames, m_info = post_v2_masks.process_clip_masks(
            clip,
            frames,
            {"masks": True},
            base_dir=self.root,
            work_dir=self.root / "work",
            evidence_dir=self.root / "ev",
            source_color_info={"already_bt709_tv": False, "space": "smpte170m", "transfer": "iec61966-2-1"},
        )
        self.assertTrue(m_info["applied"], m_info)
        self.assertFalse(m_info["failed"])
        self.assertTrue(m_info["pre_conformed_bt709"])
        self.assertTrue(m_info["layers_applied"])
        self.assertTrue(Path(m_info["track_preview"]).is_file())
        # Glow visibly lifted blue channel inside tracked region on frame 4!
        self.assertGreater(float(out_frames[4][38:48, 44:54, 2].mean()), float(frames[4][38:48, 44:54, 2].mean()) + 15.0)

        # Oversized repair mask (> 5% coverage) must safely fail/roll back without crashing pipeline!
        huge_mask = Image.new("L", (144, 96), 0)
        ImageDraw.Draw(huge_mask).rectangle([20, 15, 120, 80], fill=255)
        huge_path = self.root / "huge.png"
        huge_mask.save(huge_path)
        bad_clip = {"id": "M_BAD", "masks": {"layers": [{"type": "inpaint", "mask": str(huge_path), "max_area_ratio": 0.025}]}}
        fb_frames, bad_info = post_v2_masks.process_clip_masks(
            bad_clip, frames, {"masks": True}, base_dir=self.root, work_dir=self.root / "work2", evidence_dir=self.root / "ev2"
        )
        self.assertTrue(bad_info["failed"])
        self.assertFalse(bad_info["applied"])
        np.testing.assert_array_equal(fb_frames[0], frames[0])

    def test_p1_4_audio_denoise_deess_consistency_spatial_and_cpu_hdemucs(self):
        sr = 48000
        frames = 48  # 2.0 s -> exact 96,000 samples (2000 samples/frame)
        n = frames * post_v2_media.SAMPLES_PER_FRAME
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(42)

        # Speech-like burst [0.4..1.5s] + hiss floor + hot 7 kHz sibilance burst [0.8..1.1s]
        speech = np.zeros(n, dtype=np.float64)
        sp_mask = (t >= 0.4) & (t <= 1.5)
        speech[sp_mask] = 0.16 * np.sin(2 * np.pi * 240.0 * t[sp_mask]) + 0.10 * np.sin(2 * np.pi * 2200.0 * t[sp_mask])
        sib_mask = (t >= 0.8) & (t <= 1.1)
        speech[sib_mask] += 0.14 * np.sin(2 * np.pi * 7200.0 * t[sib_mask])
        noise = rng.normal(0.0, 0.012, size=(n, 2))
        stereo = np.column_stack([speech, speech]) + noise

        scene_tgt = {"mud_minus_body": -6.0, "presence_minus_body": -2.0}
        enhanced, rep = post_v2_audio.enhance_clip_dialogue_v2(
            stereo,
            clip_meta={"pan": 0.35, "reverb_preset": "small_room", "reverb_wet": 0.12},
            scene_vocal_target=scene_tgt,
            v2_audio_cfg={"enabled": True, "denoise": True, "deess": True, "dialogue_consistency": True},
        )
        self.assertTrue(rep["applied"], rep)
        self.assertFalse(rep["rolled_back"])
        self.assertEqual(len(enhanced), n)  # Exact 2000 samples/frame!
        self.assertIn("denoise", rep["stages_applied"])
        self.assertIn("deess", rep["stages_applied"])
        self.assertIn("spatial", rep["stages_applied"])
        # Positive pan (+0.35) pushes right channel hotter than left
        self.assertGreater(float(np.mean(enhanced[:, 1] ** 2)), float(np.mean(enhanced[:, 0] ** 2)) * 1.25)
        # De-esser tamed sibilance ratio vs raw
        self.assertLess(rep["metrics_after"]["sibilance_ratio_db"], rep["metrics_before"]["sibilance_ratio_db"])

        # Real offline CPU HDemucs vocal separation on real sample audio (short 2.5s window)
        sample_pcm = post_v2_media.decode_audio_pyav(SAMPLE_H3, sample_rate=48000, channels=2, start_s=2.0, end_s=4.5)
        hd_out, hd_info = post_v2_audio.apply_cpu_hdemucs_separation(sample_pcm, residual_attenuation_db=-4.0)
        self.assertEqual(len(hd_out), len(sample_pcm))
        self.assertTrue(hd_info["applied"], hd_info)
        self.assertEqual(hd_info["model"], "HDEMUCS_HIGH_MUSDB_PLUS_CPU")
        self.assertGreater(hd_info["vocal_energy_ratio"], 0.10)


class TestP2AndMultiVariantPipeline(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_p2_1_dynamic_captions_shared_overlays_and_auto_cover(self):
        # Dynamic Chinese wrapping avoids orphan punctuation & honors aspect char caps
        wrapped_v = post_v2_graphics.wrap_chinese_caption("雨这么大，今晚就别走了，我送你回去。", max_chars=14)
        self.assertIn("\n", wrapped_v)
        for ln in wrapped_v.splitlines():
            self.assertNotIn(ln[0], "，。！？；：、")

        pkg = post_v2_graphics.build_v2_captions(
            [(24, 96, "雨这么大，今晚就别走了，我送你回去。", "男主")],
            total_frames=120,
            aspect_ratio="9:16",
            out_height=1280,
            graphics_cfg={"template": "vertical_kinetic", "keywords": ["雨这么大", "送你回去"]},
        )
        self.assertEqual(pkg["highlighted_cue_count"], 1)
        self.assertIn("\\fad(", pkg["ass"])
        self.assertIn("\\c&H", pkg["ass"])
        self.assertNotIn("\\c&H", pkg["srt"])  # SRT stays clean plain text!
        self.assertTrue(pkg["safe_zone"]["ok"])
        self.assertGreaterEqual(pkg["safe_zone"]["bottom_clearance_pct"], 21.0)

        # Shared overlays rendered cleanly as transparent RGBA PNGs
        ovs, g_meta = post_v2_graphics.prepare_shared_overlays(
            {"graphics": {"template": "editorial_clean", "corner_badge": "STUDIO V2", "intro_overlay": {"title": "第一章", "subtitle": "雨夜"}}},
            width=640,
            height=360,
            media_dir=self.root / "v2_media",
        )
        self.assertEqual(len(ovs), 2)
        self.assertTrue(g_meta["shared_with_clean"])
        for ov in ovs:
            with Image.open(ov["path"]) as im:
                self.assertEqual(im.mode, "RGBA")
                self.assertEqual(im.size, (640, 360))

        # Auto cover rejects pitch-black slate, scores low-key night shots positively, and prefers crisp bright face frame
        dark_f = np.full((180, 320, 3), 10, dtype=np.uint8)
        lowkey_f = np.full((180, 320, 3), 8, dtype=np.uint8)
        lowkey_f[40:120, 110:210, :] = np.array([150, 125, 105], dtype=np.uint8)
        self.assertEqual(post_v2_graphics._score_cover_candidate(dark_f, None, None)["total"], -1.0)
        self.assertGreater(
            post_v2_graphics._score_cover_candidate(
                lowkey_f,
                None,
                {"bbox": [110, 40, 100, 80], "confidence": 0.90, "eyeline_y_ratio": 0.34, "face_height_ratio": 0.44},
            )["total"],
            0.30,
        )
        crisp_f = _textured_scene_frame(320, 180, base_rgb=(0.52, 0.46, 0.40), seed=3)
        cov = post_v2_graphics.generate_auto_cover(
            [
                {"clip_id": "DARK", "frame_index": 0, "frame_rgb": dark_f, "face_det": None},
                {"clip_id": "CRISP", "frame_index": 5, "frame_rgb": crisp_f, "face_det": {"bbox": [110, 30, 80, 90], "confidence": 0.92, "eyeline_y_ratio": 0.32, "face_height_ratio": 0.50}},
            ],
            self.root / "cover_out",
            width=720,
            height=1280,
            project_name="雨夜归途",
            v2_cfg={"cover": {"enabled": True, "title": "雨夜归途", "subtitle": "自动封面测试", "badge": "V2"}},
        )
        self.assertTrue(cov["applied"])
        self.assertEqual(cov["selected_clip_id"], "CRISP")
        self.assertTrue(Path(cov["cover_path"]).is_file())
        with Image.open(cov["cover_path"]) as cim:
            self.assertEqual(cim.size, (720, 1280))

    def test_p2_2_smart_reframe_smooth_track_and_multi_face_wide_safe_fallback(self):
        # 1. Single face moving smoothly across 16:9 frame -> dynamic 9:16 smooth pan track!
        frames = [_textured_scene_frame(320, 180, base_rgb=(0.42, 0.40, 0.38), seed=1) for _ in range(16)]
        track = [
            {"bbox": [40.0 + i * 12.0, 32.0, 48.0, 62.0], "confidence": 0.92, "eyeline_y_ratio": 0.30, "gaze_x_bias": 0.25}
            for i in range(16)
        ]
        fa_single = {"track": track, "all_detections": [[{"bbox": t["bbox"], "area": 48.0 * 62.0}] for t in track]}
        plan = post_v2_reframe.compute_reframe_plan(frames, target_width=180, target_height=320, face_analysis=fa_single)
        self.assertTrue(plan["applied"])
        self.assertFalse(plan["wide_safe_fallback"])
        self.assertTrue(plan["is_dynamic"])
        self.assertGreater(plan["pan_span_px"], 20)
        # Verify smoothness: max frame-to-frame jump is tightly velocity-clamped
        diffs = np.abs(np.diff(plan["x0_per_frame"]))
        self.assertLessEqual(int(np.max(diffs)), 6)

        rf_frames, rf_mp4 = post_v2_reframe.render_reframed_clip(frames, plan, self.root / "rf.mp4")
        self.assertEqual(len(rf_frames), 16)
        probed = post_v2_media.probe_media_pyav(rf_mp4)
        self.assertEqual((probed["video"]["width"], probed["video"]["height"]), (180, 320))
        self.assertTrue(probed["video"]["is_bt709_tv"])

        # 2. Wide two-person dialogue (faces at left & right edges wider than 9:16 crop) -> wide_safe_pad!
        fa_wide_duo = {
            "track": track,
            "all_detections": [
                [
                    {"bbox": [20.0, 35.0, 48.0, 60.0], "area": 2880.0},
                    {"bbox": [248.0, 35.0, 48.0, 60.0], "area": 2880.0},
                ]
                for _ in range(16)
            ],
        }
        plan_duo = post_v2_reframe.compute_reframe_plan(frames, target_width=180, target_height=320, face_analysis=fa_wide_duo)
        self.assertTrue(plan_duo["wide_safe_fallback"])
        self.assertEqual(plan_duo["mode"], "wide_safe_pad")
        self.assertEqual(plan_duo["fit_override"], "pad")

    def test_shared_analysis_multi_variant_assets_and_nle_relink_validation(self):
        """End-to-end CPU test of shared V2 pipeline + multi-variant assets + real NLE 5-format validation."""
        f1 = [_textured_scene_frame(320, 180, base_rgb=(0.48, 0.44, 0.38), shadow_floor=0.04, seed=10 + i) for i in range(24)]
        f2 = [_textured_scene_frame(320, 180, base_rgb=(0.28, 0.34, 0.42), shadow_floor=0.14, seed=40 + i) for i in range(24)]
        sr = 48000
        t = np.arange(sr) / sr
        tone = (0.12 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        p1 = _make_pyav_clip(self.root / "h3_01.mp4", f1, audio_pcm=np.column_stack([tone, tone]))
        p2 = _make_pyav_clip(self.root / "flow_02.mp4", f2, audio_pcm=np.column_stack([tone, tone]), color_space_code=6, color_trc_code=13)

        edl = {
            "fps": 24,
            "aspect_ratio": "16:9",
            "width": 320,
            "height": 180,
            "total_frames": 48,
            "clips": [
                {
                    "id": "H01", "scene_id": "SC1", "is_hero": True, "src": str(p1),
                    "in": 0.0, "out": 1.0, "frames": 24, "subs": [[0.15, 0.85, "第一句测试字幕。"]],
                    "origin": {"engine": "h3", "path": str(p1), "sha256": post_v2_media.file_sha256(p1), "fps": "24", "sample_rate": 48000},
                },
                {
                    "id": "F02", "scene_id": "SC1", "src": str(p2),
                    "in": 0.0, "out": 1.0, "frames": 24, "subs": [[0.15, 0.85, "第二句跨模型对齐字幕。"]],
                    "origin": {"engine": "flow", "path": str(p2), "sha256": post_v2_media.file_sha256(p2), "fps": "24", "sample_rate": 48000},
                },
            ],
            "post": {"optical_preset": "none", "audio_profile": "commercial_web"},
        }
        v2_cfg = post_v2_media.normalize_v2_config({
            "match": True,
            "faces": False,
            "temporal": True,
            "captions": "off",
            "rhythm": "suggest",
            "masks": False,
            "audio": True,
            "graphics": {"enabled": True, "template": "editorial_clean", "keywords": ["跨模型"], "corner_badge": "V2 TEST"},
            "cover": {"enabled": True, "title": "混剪测试"},
            "variants": [{"name": "vertical", "aspect_ratio": "9:16", "width": 180}],
        })

        out_dir = self.root / "delivery_v2"
        shared = post_v2.run_shared_v2_analysis_and_clip_pipeline(
            edl,
            v2_cfg,
            base_dir=self.root,
            work_media_dir=out_dir / "v2_media",
            evidence_dir=out_dir / "v2_evidence",
            persist_media=True,
        )
        # Flow clip F02 had milky black + cool WB mismatch -> accepted & persisted in v2_media/!
        rep_f02 = next(c for c in shared["clips"] if c["id"] == "F02")
        self.assertEqual(rep_f02["decision"], "accepted")
        self.assertTrue(rep_f02["applied"])
        self.assertTrue(Path(rep_f02["derived_media_path"]).is_file())
        self.assertTrue(Path(rep_f02["review"]["review_image"]).is_file())

        # Build primary (16:9) + vertical (9:16) variants reusing the single shared pass
        variants = post_v2_reframe.resolve_variant_specs(shared["edl"], v2_cfg)
        self.assertEqual([v["name"] for v in variants], ["primary", "vertical"])

        for var in variants:
            vdir = out_dir if var["is_primary"] else (out_dir / "variants" / var["name"])
            v_edl, v_meta = post_v2._build_variant_edl_and_assets(
                shared["edl"], var, shared, v2_cfg, variant_dir=vdir, name="Film"
            )
            self.assertTrue(v_meta["captions_packaging"]["safe_zone"]["ok"])
            self.assertTrue(Path(v_meta["cover"]["cover_path"]).is_file())
            self.assertEqual([c["origin"]["engine"] for c in v_edl["clips"]], ["h3", "flow"])

            # Verify NLE 5-format round-trip relinks cleanly against persisted v2_media + 4 stems!
            stems_dir = vdir / "Film-stems"
            stems_map = {}
            pcm_48 = np.zeros((48 * 2000, 2), dtype=np.float64)
            for s_key in ("A1_dialogue", "A2_sfx", "A3_roomtone", "A4_music"):
                sp = post_v2_media.write_wav_24bit_pyav(stems_dir / f"{s_key}.wav", pcm_48)
                stems_map[s_key] = str(sp)
            me_p = post_v2_media.write_wav_24bit_pyav(stems_dir / "me_mix.wav", pcm_48)
            mm_p = post_v2_media.write_wav_24bit_pyav(stems_dir / "master_mix.wav", pcm_48)
            cdl_p = post_color.write_asc_cdl(shared["color_analysis"], vdir / "Film.cdl")
            srt_p = vdir / "Film.srt"
            srt_p.write_text(v_edl["post"]["custom_captions"]["srt"], encoding="utf-8-sig")

            ir_clips = []
            for idx_c, c in enumerate(v_edl["clips"]):
                ov = c.get("video_override")
                c_path = ov["src"] if isinstance(ov, dict) else c["src"]
                ir_clips.append({
                    "index": idx_c,
                    "id": c["id"],
                    "origin": c["origin"],
                    "scene_id": c["scene_id"],
                    "source_path": c_path,
                    "conformed_path": c_path,
                    "src_in_frames": 0,
                    "src_out_frames": 24,
                    "timeline_in_frames": idx_c * 24,
                    "timeline_duration_frames": 24,
                    "speed": 1.0,
                    "transition_in": {"type": "cut", "frames": 0},
                    "j_cut_frames": 0,
                    "l_cut_frames": 0,
                })
            ir_doc = {
                "schema_version": "flow_edit_ir.v1",
                "project_name": "Film",
                "fps": 24,
                "width": var["width"],
                "height": var["height"],
                "aspect_ratio": var["aspect_ratio"],
                "total_frames": 48,
                "cdl_path": str(cdl_p),
                "outputs": {
                    "srt_path": str(srt_p),
                    "master_wav": str(mm_p),
                    "me_wav": str(me_p),
                    "stems": stems_map,
                },
                "clips": ir_clips,
                "subtitles": v_edl["post"]["custom_captions"]["subtitles"],
                "markers": [],
            }
            ir_path = post_v2_media.write_json(vdir / "Film.edit_ir.json", ir_doc)
            nle_res = post_nle.export_all(ir_path, vdir / "NLE", validate=True)
            self.assertTrue(nle_res["validation"]["ok"], nle_res["validation"]["errors"])
            self.assertEqual(len(nle_res["validation"]["formats"]), 5)

    @unittest.skipUnless(HAS_FFMPEG_CLI, "Needs host ffmpeg + ffprobe binaries for full FFmpeg end-to-end delivery")
    def test_full_ffmpeg_post_delivery_v2_multivariant_and_no_clobber(self):
        """Full host-side FFmpeg 9.0.2 round-trip via scripts/post_delivery.py --v2."""
        f_flow = [_textured_scene_frame(320, 180, base_rgb=(0.30, 0.35, 0.42), shadow_floor=0.13, seed=i) for i in range(48)]
        sr = 48000
        t = np.arange(sr * 2) / sr
        tone = (0.14 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        p_flow = _make_pyav_clip(self.root / "flow_sim.mp4", f_flow, audio_pcm=np.column_stack([tone, tone]), color_space_code=6, color_trc_code=13)

        tl = self.root / "v2_e2e.json"
        tl.write_text(json.dumps({
            "fps": 24,
            "aspect_ratio": "16:9",
            "width": 640,
            "clips": [
                {"id": "H01", "engine": "h3", "scene_id": "S1", "is_hero": True, "src": str(SAMPLE_H3), "in_frame": 48, "out_frame": 120, "fit": "crop", "subs": [[2.25, 4.90, "雨这么大，今晚就别走了，我送你回去。"]]},
                {"id": "F02", "engine": "flow", "scene_id": "S1", "src": str(p_flow), "in": 0.0, "out": 2.0, "frames": 48, "subs": [[0.2, 1.6, "测试跨模型自动配色与多版本交付。"]]},
            ],
            "post": {"optical_preset": "none", "audio_profile": "commercial_web"},
            "v2": {
                "match": True, "faces": True, "temporal": True, "captions": "align",
                "rhythm": "suggest", "audio": True, "graphics": {"enabled": True, "corner_badge": "V2"},
                "cover": True,
                "variants": [{"name": "vertical", "aspect_ratio": "9:16", "width": 360}],
            },
        }), encoding="utf-8")

        out_dir = self.root / "v2_delivery"
        self.assertTrue(post_delivery.deliver(tl, out_dir, name="Film", check=True, v2=True))
        self.assertFalse(out_dir.exists())
        self.assertTrue(post_delivery.deliver(tl, out_dir, name="Film", v2=True))

        deliv = json.loads((out_dir / "delivery.json").read_text(encoding="utf-8"))
        self.assertTrue(deliv["ok"])
        self.assertIn("primary", deliv["variants"])
        self.assertIn("vertical", deliv["variants"])
        self.assertTrue((out_dir / "v2_report.json").is_file())
        self.assertTrue((out_dir / "cover.png").is_file())
        self.assertTrue((out_dir / "variants" / "vertical" / "Film.mp4").is_file())
        self.assertTrue((out_dir / "variants" / "vertical" / "Film-clean.mp4").is_file())
        self.assertTrue((out_dir / "variants" / "vertical" / "QC" / "qc_report.json").is_file())
        self.assertTrue((out_dir / "variants" / "vertical" / "nle_validation.json").is_file())
        self.assertTrue((out_dir / "variants" / "vertical" / "cover.png").is_file())

        # Refuse silent overwrite
        with self.assertRaises(FileExistsError):
            post_delivery.deliver(tl, out_dir, name="Film", v2=True)


if __name__ == "__main__":
    unittest.main()
