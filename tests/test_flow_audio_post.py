"""Unit and CPU integration tests for scripts/flow_audio_post.py (4-stem Murch audio post)."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from config_loader import load_config, resolve_binary
import flow_audio_post as audio_post

CFG = load_config()
FF = str(resolve_binary(CFG["ffmpeg"], "ffmpeg"))
PROBE = str(resolve_binary(CFG["ffprobe"], "ffprobe"))
HAS_FFMPEG = bool(shutil.which(FF) and shutil.which(PROBE))


def _make_tone_clip(path: Path, freq: float, duration_s: float, *, gain_db: float = -18.0, noise_db: float = -50.0) -> Path:
    """Create a synthetic stereo MP4 with controlled tone + subtle room noise."""
    lin = 10.0 ** (gain_db / 20.0)
    nlin = 10.0 ** (noise_db / 20.0)
    expr = f"{lin:.6f}*sin(2*PI*{freq}*t)+{nlin:.6f}*random(0)"
    subprocess.run(
        [
            FF, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=0x304050:s=160x160:r=24:d={duration_s}",
            "-f", "lavfi", "-i", f"aevalsrc={expr}|{expr}:s=48000:d={duration_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            str(path),
        ],
        check=True,
    )
    return path


def _make_wav_from_array(path: Path, samples: np.ndarray) -> Path:
    return audio_post._write_wav_24bit(FF, path, samples)


def _read_wav_f64(path: Path) -> np.ndarray:
    return audio_post._decode_audio_f64(FF, path)


@unittest.skipUnless(HAS_FFMPEG, "Needs ffmpeg + ffprobe")
class FlowAudioPostTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_per_clip_leveling_fixes_wild_intershot_swing(self):
        quiet = _make_tone_clip(self.root / "quiet.mp4", 440.0, 3.0, gain_db=-33.0, noise_db=-65.0)
        loud = _make_tone_clip(self.root / "loud.mp4", 520.0, 3.0, gain_db=-13.0, noise_db=-55.0)
        clips = [
            {"id": "S01_quiet", "src": str(quiet), "in": 0.25, "out": 2.25, "frames": 48, "has_dialogue": True},
            {"id": "S02_loud", "src": str(loud), "in": 0.25, "out": 2.25, "frames": 48, "has_dialogue": True},
        ]
        res = audio_post.mix_commercial_audio(
            clips,
            {"audio_profile": "commercial_web", "room_tone": False},
            self.root / "stems",
            FF,
            PROBE,
        )
        # Raw swing is ~17-20 LU; leveled swing must collapse dramatically (< 3.5 LU)
        self.assertGreater(res["swing_summary"]["raw_range_lu"], 14.0)
        self.assertLess(res["swing_summary"]["leveled_range_lu"], 3.5)
        self.assertTrue(res["mastering"]["verified"])
        self.assertAlmostEqual(res["ebur128"]["integrated_lufs"], -14.0, delta=0.5)
        self.assertLessEqual(res["ebur128"]["true_peak_dbtp"], -0.98)

    def test_equal_power_crossfade_eliminates_cut_dropout(self):
        c1 = _make_tone_clip(self.root / "c1.mp4", 440.0, 3.0, gain_db=-18.0, noise_db=-70.0)
        c2 = _make_tone_clip(self.root / "c2.mp4", 440.0, 3.0, gain_db=-18.0, noise_db=-70.0)
        clips = [
            {"id": "C1", "src": str(c1), "in": 0.0, "out": 2.0, "frames": 48},
            {"id": "C2", "src": str(c2), "in": 0.0, "out": 2.0, "frames": 48},
        ]
        res = audio_post.mix_commercial_audio(
            clips,
            {"audio_profile": "commercial_web", "crossfade_ms": 28.0, "room_tone": False, "dialogue_cleanup": False},
            self.root / "xf",
            FF,
            PROBE,
        )
        a1 = _read_wav_f64(Path(res["stems"]["A1_dialogue"]))
        self.assertEqual(len(a1), 96 * 2000)

        # Inspect 5 ms sliding RMS across +/-20 ms around cut point at t = 2.0 s (sample 96000)
        cut = 48 * 2000
        steady_rms = math.sqrt(float(np.mean(a1[cut - 24000:cut - 12000] ** 2)))
        win = 240  # 5 ms
        min_cut_rms = min(
            math.sqrt(float(np.mean(a1[p:p + win] ** 2)))
            for p in range(cut - 960, cut + 960 - win, 48)
        )
        # Old 7.5ms fade-to-silence dropped to < -35 dB; equal-power crossfade stays solid (>= -6 dB of steady)
        drop_db = 20.0 * math.log10(max(min_cut_rms, 1e-12) / max(steady_rms, 1e-12))
        self.assertGreater(drop_db, -6.0, f"Unexpected cut dropout of {drop_db:.2f} dB")

    def test_j_cut_and_l_cut_sample_accurate_and_collision_free_events(self):
        low = _make_tone_clip(self.root / "low.mp4", 300.0, 4.0, gain_db=-18.0, noise_db=-75.0)
        high = _make_tone_clip(self.root / "high.mp4", 1200.0, 4.0, gain_db=-18.0, noise_db=-75.0)

        # J-Cut test: Clip 2 audio pre-laps 0.5 s (12 frames) BEFORE the video cut at frame 48 (2.0 s)
        clips_j = [
            {"id": "S01", "src": str(low), "in": 1.0, "out": 3.0, "frames": 48},
            {"id": "S02", "src": str(high), "in": 1.0, "out": 3.0, "frames": 48, "j_cut_s": 0.5},
        ]
        res_j = audio_post.mix_commercial_audio(
            clips_j,
            {"audio_profile": "commercial_web", "room_tone": False, "dialogue_cleanup": False},
            self.root / "jcut",
            FF,
            PROBE,
        )
        a1_j = _read_wav_f64(Path(res_j["stems"]["A1_dialogue"]))
        # Measure 1200 Hz DFT magnitude inside [1.6s, 1.9s] (BEFORE the 2.0s video cut!)
        seg = a1_j[int(1.6 * 48000):int(1.9 * 48000), 0]
        t = np.arange(len(seg)) / 48000.0
        mag_1200 = abs(np.mean(seg * np.exp(-2j * np.pi * 1200.0 * t)))
        self.assertGreater(mag_1200, 0.015, "J-cut incoming 1200 Hz audio missing before video cut")

        # Lane -1 audio_events must reflect shifted J-cut split at frame 36 and have zero overlap
        lane1 = [e for e in res_j["audio_events"] if e["lane"] == -1]
        self.assertEqual(len(lane1), 2)
        self.assertEqual((lane1[0]["timeline_in_frames"], lane1[0]["duration_frames"]), (0, 36))
        self.assertEqual((lane1[1]["timeline_in_frames"], lane1[1]["duration_frames"]), (36, 60))

        # L-Cut test: Clip 1 audio lingers 0.5 s (12 frames) AFTER the video cut at frame 48 (2.0 s)
        clips_l = [
            {"id": "S01", "src": str(low), "in": 1.0, "out": 3.0, "frames": 48, "l_cut_s": 0.5},
            {"id": "S02", "src": str(high), "in": 1.0, "out": 3.0, "frames": 48},
        ]
        res_l = audio_post.mix_commercial_audio(
            clips_l,
            {"audio_profile": "commercial_web", "room_tone": False, "dialogue_cleanup": False},
            self.root / "lcut",
            FF,
            PROBE,
        )
        a1_l = _read_wav_f64(Path(res_l["stems"]["A1_dialogue"]))
        seg_l = a1_l[int(2.1 * 48000):int(2.4 * 48000), 0]
        tl = np.arange(len(seg_l)) / 48000.0
        mag_300 = abs(np.mean(seg_l * np.exp(-2j * np.pi * 300.0 * tl)))
        self.assertGreater(mag_300, 0.015, "L-cut lingering 300 Hz audio missing after video cut")
        lane1_l = [e for e in res_l["audio_events"] if e["lane"] == -1]
        self.assertEqual((lane1_l[0]["timeline_in_frames"], lane1_l[0]["duration_frames"]), (0, 60))
        self.assertEqual((lane1_l[1]["timeline_in_frames"], lane1_l[1]["duration_frames"]), (60, 36))

    def test_four_stems_bgm_ducking_speech_carve_vacuum_sfx_and_roomtone(self):
        # 5-second dialogue track: quiet [0..1.2s], active speech [1.2..2.8s], quiet [2.8..5.0s]
        sr = 48000
        n = 5 * sr
        t = np.arange(n) / sr
        rng = np.random.default_rng(7)
        # Subtle ambience everywhere + strong speech-like tone burst in [1.2, 2.8]
        dlg = rng.standard_normal((n, 2)) * 0.0015
        burst_mask = (t >= 1.2) & (t < 2.8)
        speech_wave = 0.22 * np.sin(2 * np.pi * 320.0 * t) + 0.10 * np.sin(2 * np.pi * 1100.0 * t)
        dlg[burst_mask, 0] += speech_wave[burst_mask]
        dlg[burst_mask, 1] += speech_wave[burst_mask]
        dlg_wav = _make_wav_from_array(self.root / "dlg.wav", dlg)
        dlg_mp4 = self.root / "dlg.mp4"
        subprocess.run(
            [
                FF, "-hide_banner", "-nostdin", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=160x160:r=24:d=5",
                "-i", str(dlg_wav),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(dlg_mp4),
            ],
            check=True,
        )

        # Steady two-tone BGM (400 Hz + 2400 Hz) so we can verify both ducking AND 2.4 kHz carve!
        bgm_sig = 0.20 * np.sin(2 * np.pi * 400.0 * t) + 0.20 * np.sin(2 * np.pi * 2400.0 * t)
        bgm_wav = _make_wav_from_array(self.root / "bgm.wav", np.column_stack([bgm_sig, bgm_sig]))

        # Short 0.3s SFX ping at 1600 Hz
        n_sfx = int(0.3 * sr)
        ts = np.arange(n_sfx) / sr
        sfx_sig = 0.35 * np.sin(2 * np.pi * 1600.0 * ts)
        sfx_wav = _make_wav_from_array(self.root / "sfx.wav", np.column_stack([sfx_sig, sfx_sig]))

        clips = [{"id": "S01", "src": str(dlg_mp4), "in": 0.0, "out": 5.0, "frames": 120}]
        post_cfg = {
            "audio_profile": "commercial_web",
            "room_tone": "auto",
            "bgm": {
                "path": str(bgm_wav),
                "duck_db": -6.0,
                "duck_lookahead_ms": 50.0,
                "speech_carve_hz": 2400.0,
                "speech_carve_db": -2.5,
                "fade_in_s": 0.05,
                "fade_out_s": 0.05,
            },
            "sfx": [{"path": str(sfx_wav), "name": "whoosh", "at_frame": 12, "gain_db": -3.0}],
            "audio_vacuum": [{"start_s": 3.4, "end_s": 4.2, "depth_db": -60.0, "fade_ms": 30.0}],
        }
        out_dir = self.root / "full_mix"
        res = audio_post.mix_commercial_audio(clips, post_cfg, out_dir, FF, PROBE)

        # 1. All 6 WAV files exist, 48 kHz, 24-bit, stereo, exact 120 frames = 240000 samples
        all_paths = [
            Path(res["stems"]["A1_dialogue"]),
            Path(res["stems"]["A2_sfx"]),
            Path(res["stems"]["A3_roomtone"]),
            Path(res["stems"]["A4_music"]),
            Path(res["me_mix"]),
            Path(res["master_mix"]),
        ]
        for p in all_paths:
            self.assertTrue(p.is_file(), f"Missing stem {p}")
            info = audio_post.probe_audio_info(PROBE, p)
            self.assertEqual(info["sample_rate"], 48000, f"Wrong sample rate in {p.name}")
            self.assertEqual(info["channels"], 2)
            self.assertEqual(info["codec_name"], "pcm_s24le")
            arr = _read_wav_f64(p)
            self.assertEqual(len(arr), 120 * 2000, f"Length mismatch in {p.name}")

        # 2. A3 roomtone spans cleanly beneath dialogue
        a1 = _read_wav_f64(Path(res["stems"]["A1_dialogue"]))
        a3 = _read_wav_f64(Path(res["stems"]["A3_roomtone"]))
        dlg_rms_db = audio_post._rms_db(a1[int(1.4 * sr):int(2.6 * sr)])
        rt_rms_db = audio_post._rms_db(a3)
        self.assertGreater(rt_rms_db, -65.0)
        self.assertLess(rt_rms_db, dlg_rms_db - 18.0)

        # 3. A4 music ducks by ~-6 dB during speech [1.5..2.5s] vs non-speech [0.3..0.8s]
        a4 = _read_wav_f64(Path(res["stems"]["A4_music"]))
        bgm_open_db = audio_post._rms_db(a4[int(0.3 * sr):int(0.8 * sr)])
        bgm_duck_db = audio_post._rms_db(a4[int(1.5 * sr):int(2.5 * sr)])
        duck_delta = bgm_duck_db - bgm_open_db
        self.assertLess(duck_delta, -4.0, f"Expected >= 4 dB ducking, got {duck_delta:.2f} dB")
        self.assertGreater(duck_delta, -8.5, f"Over-ducked: {duck_delta:.2f} dB")

        # 4. 50ms lookahead: BGM starts dipping BEFORE speech onset at 1.20 s (check [1.16..1.19s])
        bgm_pre_speech_db = audio_post._rms_db(a4[int(1.16 * sr):int(1.19 * sr)])
        self.assertLess(bgm_pre_speech_db, bgm_open_db - 0.8, "Lookahead did not anticipate speech onset")

        # 5. Speech-band carve (2.4 kHz -2.5 dB vs 400 Hz)
        open_seg = a4[int(0.3 * sr):int(0.8 * sr), 0]
        to = np.arange(len(open_seg)) / sr
        mag_400 = abs(np.mean(open_seg * np.exp(-2j * np.pi * 400.0 * to)))
        mag_2400 = abs(np.mean(open_seg * np.exp(-2j * np.pi * 2400.0 * to)))
        carve_db = 20.0 * math.log10(max(mag_2400, 1e-12) / max(mag_400, 1e-12))
        self.assertAlmostEqual(carve_db, -2.5, delta=0.5)

        # 6. Scripted audio_vacuum silences A4 inside [3.5..4.1s]
        vac_db = audio_post._rms_db(a4[int(3.5 * sr):int(4.1 * sr)])
        self.assertLess(vac_db, -50.0, f"Audio vacuum failed, level={vac_db:.2f} dBFS")

        # 7. Frame-locked SFX ping at frame 12 (0.50 s)
        a2 = _read_wav_f64(Path(res["stems"]["A2_sfx"]))
        sfx_on_db = audio_post._rms_db(a2[int(0.55 * sr):int(0.75 * sr)])
        sfx_off_db = audio_post._rms_db(a2[int(2.0 * sr):int(2.5 * sr)])
        self.assertGreater(sfx_on_db, -30.0)
        self.assertLess(sfx_off_db, -90.0)

        # 8. Check audio_events lanes (-1..-4) have zero same-lane overlap
        by_lane: dict[int, list[dict]] = {}
        for ev in res["audio_events"]:
            by_lane.setdefault(ev["lane"], []).append(ev)
        self.assertEqual(set(by_lane.keys()), {-1, -2, -3, -4})
        for lane, evs in by_lane.items():
            evs_s = sorted(evs, key=lambda x: x["timeline_in_frames"])
            for a, b in zip(evs_s, evs_s[1:]):
                self.assertLessEqual(
                    a["timeline_in_frames"] + a["duration_frames"],
                    b["timeline_in_frames"],
                    f"Same-lane collision on lane {lane}: {a} vs {b}",
                )

    def test_all_four_loudness_profiles_and_48khz_no_192khz_trap(self):
        src = _make_tone_clip(self.root / "voice.mp4", 440.0, 4.0, gain_db=-22.0, noise_db=-65.0)
        clips = [{"id": "V1", "src": str(src), "in": 0.0, "out": 3.5, "frames": 84}]
        for name, spec in audio_post.AUDIO_PROFILES.items():
            with self.subTest(profile=name):
                res = audio_post.mix_commercial_audio(
                    clips,
                    {"audio_profile": name, "room_tone": False},
                    self.root / f"prof_{name}",
                    FF,
                    PROBE,
                )
                self.assertTrue(res["mastering"]["verified"], f"Profile {name} failed verification: {res['ebur128']}")
                self.assertAlmostEqual(res["ebur128"]["integrated_lufs"], spec["target_lufs"], delta=0.5)
                self.assertLessEqual(res["ebur128"]["true_peak_dbtp"], spec["target_tp_dbtp"] + 0.02)
                info = audio_post.probe_audio_info(PROBE, res["master_mix"])
                # Explicit guard against FFmpeg loudnorm 192 kHz upsample trap
                self.assertEqual(info["sample_rate"], 48000)

    def test_all_muted_and_supplied_room_tone_loop(self):
        src = _make_tone_clip(self.root / "s.mp4", 440.0, 2.0, gain_db=-18.0)
        # Muted timeline must succeed cleanly with exact-length silent WAVs
        res_m = audio_post.mix_commercial_audio(
            [{"id": "M1", "src": str(src), "in": 0.0, "out": 2.0, "frames": 48, "mute": True}],
            {"audio_profile": "commercial_web", "room_tone": False},
            self.root / "muted",
            FF,
            PROBE,
        )
        self.assertTrue(res_m["mastering"]["silent"])
        self.assertEqual(len(_read_wav_f64(Path(res_m["master_mix"]))), 48 * 2000)

        # Short 0.5 s supplied room tone seamlessly loops to 3.0 s
        sr = 48000
        rng = np.random.default_rng(42)
        short_rt = rng.standard_normal((sr // 2, 2)) * 0.01
        rt_wav = _make_wav_from_array(self.root / "room.wav", short_rt)
        res_rt = audio_post.mix_commercial_audio(
            [{"id": "C1", "src": str(src), "in": 0.0, "out": 2.0, "frames": 48}],
            {"audio_profile": "commercial_web", "room_tone": {"path": str(rt_wav), "level_db": -36.0}},
            self.root / "rt_test",
            FF,
            PROBE,
        )
        self.assertEqual(res_rt["room_tone"]["mode"], "supplied")
        self.assertEqual(len(_read_wav_f64(Path(res_rt["stems"]["A3_roomtone"]))), 48 * 2000)

    def test_aac_headroom_and_closed_loop_true_peak_guard_on_spiky_transients(self):
        # Construct a harsh transient + broadband waveform prone to lossy AAC MDCT True-Peak overshoot
        sr = 48000
        n = 4 * sr
        t = np.arange(n) / sr
        rng = np.random.default_rng(123)
        sig = 0.25 * np.sin(2 * np.pi * 620.0 * t) + 0.12 * np.sin(2 * np.pi * 3100.0 * t)
        # Inject sharp percussive clicks/transients every 0.2 s
        for pos in range(sr // 5, n - 400, sr // 5):
            burst = np.exp(-np.arange(300) / 18.0) * rng.standard_normal(300) * 1.4
            sig[pos:pos + 300] += burst
        sig = np.clip(sig, -0.98, 0.98)
        spiky_wav = _make_wav_from_array(self.root / "spiky.wav", np.column_stack([sig, sig]))
        spiky_mp4 = self.root / "spiky.mp4"
        subprocess.run(
            [
                FF, "-hide_banner", "-nostdin", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x405060:s=160x160:r=24:d=4",
                "-i", str(spiky_wav),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest",
                str(spiky_mp4),
            ],
            check=True,
        )
        res = audio_post.mix_commercial_audio(
            [{"id": "SPK", "src": str(spiky_mp4), "in": 0.0, "out": 4.0, "frames": 96}],
            {"audio_profile": "commercial_web", "room_tone": False},
            self.root / "spiky_out",
            FF,
            PROBE,
        )
        # Master WAV must include built-in AAC headroom (<= -1.55 dBTP for -1.0 dBTP target)
        self.assertLessEqual(res["ebur128"]["true_peak_dbtp"], -1.55)
        self.assertAlmostEqual(res["ebur128"]["integrated_lufs"], -14.0, delta=0.5)

        # Delivered 320k AAC must strictly stay <= -1.0 dBTP and within +/-0.5 LU
        m4a = self.root / "spiky_out" / "verified.m4a"
        aac_res = audio_post.encode_verified_aac(
            FF,
            Path(res["master_mix"]),
            m4a,
            target_lufs=-14.0,
            target_tp_dbtp=-1.0,
            bitrate="320k",
            total_samples=res["total_samples"],
        )
        self.assertTrue(aac_res["verified"], f"AAC verification failed: {aac_res}")
        self.assertLessEqual(aac_res["ebur128"]["true_peak_dbtp"], -1.0)
        self.assertAlmostEqual(aac_res["ebur128"]["integrated_lufs"], -14.0, delta=0.5)

    def test_google_flow_aac_priming_zero_hole_repaired_without_lipsync_shift(self):
        # Simulate Google Flow raw MP4 encoding: Clip 2 starts with 40 ms of dead digital zero
        # (-inf dBFS) followed immediately by speech/tone at t = 0.040 s (like Duoxie S16.mp4).
        sr = 48000
        n = 3 * sr
        t = np.arange(n) / sr
        rng = np.random.default_rng(99)

        # Clip 1: continuous speech + natural ambience
        c1_arr = rng.standard_normal((n, 2)) * 0.008 + 0.14 * np.sin(2 * np.pi * 350.0 * t)[:, None]
        # Clip 2: 40 ms dead digital zeros at head, then natural ambience + speech burst at t=0.04..1.5s
        c2_arr = rng.standard_normal((n, 2)) * 0.008
        onset = int(0.040 * sr)
        speech_end = int(1.500 * sr)
        c2_arr[onset:speech_end] += 0.18 * np.sin(2 * np.pi * 920.0 * t[onset:speech_end])[:, None]
        c2_arr[:onset] = 0.0  # Dead digital zero AAC priming hole!

        c1_wav = _make_wav_from_array(self.root / "flow_c1.wav", c1_arr)
        c2_wav = _make_wav_from_array(self.root / "flow_c2.wav", c2_arr)
        c1_mp4 = self.root / "flow_c1.mp4"
        c2_mp4 = self.root / "flow_c2.mp4"
        for wav_p, mp4_p in ((c1_wav, c1_mp4), (c2_wav, c2_mp4)):
            subprocess.run(
                [
                    FF, "-hide_banner", "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=0x404040:s=160x160:r=24:d=3",
                    "-i", str(wav_p),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    str(mp4_p),
                ],
                check=True,
            )

        clips = [
            {"id": "S15", "src": str(c1_mp4), "in": 0.0, "out": 2.0, "frames": 48},
            {"id": "S16", "src": str(c2_mp4), "in": 0.0, "out": 2.0, "frames": 48},
        ]
        res = audio_post.mix_commercial_audio(
            clips,
            {"audio_profile": "commercial_web", "room_tone": "auto"},
            self.root / "priming_fix",
            FF,
            PROBE,
        )
        # Verify S16 leading priming zero hole was detected and repaired
        s16_meta = res["per_clip_lufs"][1]
        self.assertGreater(s16_meta["priming_repaired_ms"]["lead_repaired_ms"], 20.0)

        # Verify no severe cut-boundary dropout at t = 2.0 s (3 ms sliding window across +/-15 ms)
        master = _read_wav_f64(Path(res["master_mix"]))
        cut = 48 * 2000
        left_db = audio_post._rms_db(master[cut - int(0.080 * sr):cut - int(0.020 * sr)])
        right_db = audio_post._rms_db(master[cut + int(0.020 * sr):cut + int(0.080 * sr)])
        center_min_db = min(
            audio_post._rms_db(master[p - 72:p + 72])
            for p in range(cut - int(0.015 * sr), cut + int(0.015 * sr) + 1, 24)
        )
        dip_db = min(left_db, right_db) - center_min_db
        self.assertLess(dip_db, 14.0, f"Cut dropout persisted after priming repair: dip={dip_db:.2f} dB")

        # Verify lip-sync timing is NOT shifted: 920 Hz onset stays after cut + 35 ms and strong at cut + 60..200 ms
        post_seg = master[cut + int(0.060 * sr):cut + int(0.200 * sr), 0]
        tp = np.arange(len(post_seg)) / sr
        mag_920_post = abs(np.mean(post_seg * np.exp(-2j * np.pi * 920.0 * tp)))
        pre_seg = master[cut + int(0.005 * sr):cut + int(0.030 * sr), 0]
        tpr = np.arange(len(pre_seg)) / sr
        mag_920_pre = abs(np.mean(pre_seg * np.exp(-2j * np.pi * 920.0 * tpr)))
        self.assertGreater(mag_920_post, 0.03, "Clip 2 speech missing after priming repair")
        self.assertLess(mag_920_pre, mag_920_post * 0.35, "Priming repair shifted speech onset early")

        # Verify auto-calibrated A3_roomtone sits in realistic [-48, -30] dBFS floor (not -57 dBFS)
        a3 = _read_wav_f64(Path(res["stems"]["A3_roomtone"]))
        a3_db = audio_post._rms_db(a3)
        self.assertGreater(a3_db, -48.0)
        self.assertLess(a3_db, -28.0)


if __name__ == "__main__":
    unittest.main()
