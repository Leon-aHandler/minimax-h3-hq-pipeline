"""CPU tests for the Flow Omni edit timeline and output safety."""
from __future__ import annotations

import array
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flow_omni_edit as edit


class Workspace(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.timeline = self.root / "timeline.json"
        self.output = self.root / "output"
        self.log = self.enterContext(redirect_stdout(io.StringIO()))

    def write(self, edl):
        self.timeline.write_text(json.dumps(edl, ensure_ascii=False), encoding="utf-8-sig")

    def run_cli(self, *args):
        edit.main([str(self.timeline), "--out-dir", str(self.output), *args])


class TimelineTests(Workspace):
    def setUp(self):
        super().setUp()
        (self.root / "源.mp4").touch()
        info = ({"width": 720, "height": 1280, "duration": "8.0"}, {"channels": 2}, 8.0)
        self.probe = self.enterContext(patch.object(edit, "inspect", return_value=info))
        self.clip = {"src": "源.mp4", "in": 0.5, "out": 6.5, "frames": 120}

    def test_standalone_script_from_other_directory(self):
        command = [sys.executable, "-B", "-X", "utf8", edit.__file__, "--help"]
        help_text = subprocess.check_output(command, cwd=self.root, encoding="utf-8")
        self.assertIn("--out-dir", help_text)
        self.assertIn(edit.NAME, help_text)

    def test_cli_requires_timeline_and_directory_and_exclusive_flags(self):
        args = ["timeline.json", "--out-dir", "output"]
        bad = [[], args[:1], args[1:], args + ["--check", "--test"], args + ["--duration", "1", "--frames", "24"]]
        for argv in bad:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                edit.main(argv)
            self.assertEqual(err.exception.code, 2)

    def test_defaults_and_explicit_duration(self):
        self.assertEqual(edit.target_frames({}), 720)
        self.assertEqual(edit.target_frames({"total_frames": 93}), 93)
        self.assertEqual(edit.target_frames({"total_frames": 93}, frames=25), 25)
        self.assertEqual(edit.target_frames({"total_frames": 93}, duration=1.25), 30)
        for bad in (False, 0, 20.5, "720", -4):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit.target_frames({"total_frames": bad})
        for bad in (0, 1.01, float("inf"), -2, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit.target_frames({}, duration=bad)

    def test_check_reuses_local_file_probe_and_leaves_no_outputs(self):
        self.write({"clips": [self.clip] * 6})
        self.run_cli("--check")
        self.probe.assert_called_once_with((self.root / "源.mp4").resolve())
        self.assertIn("720x1280  720 frames  30.000s", self.log.getvalue())
        self.run_cli("--duration", "30", "--width", "1080", "--check")
        self.assertIn("1080x1920", self.log.getvalue())
        self.assertFalse(self.output.exists())

    def test_check_can_validate_an_existing_cut_without_replacing_it(self):
        self.write({"clips": [self.clip] * 6})
        self.output.mkdir()
        mp4 = self.output / (edit.NAME + ".mp4")
        mp4.write_bytes(b"original")
        self.run_cli("--check")
        self.assertEqual(mp4.read_bytes(), b"original")
        with self.assertRaises(FileExistsError):
            edit.conform(self.timeline, self.output)

    def test_wrong_length_rejected_before_media_access(self):
        for bad in (719, 721, False, 720.0, 0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit.plan({"clips": [dict(self.clip, frames=bad)]}, self.root, 720)
        self.probe.assert_not_called()

    def test_bad_source_or_timeline_options(self):
        for override in ({"in": -1}, {"in": 6.5}, {"out": 9}, {"out": float("nan")}, {"gain": False},
                         {"fit": "scale"}, {"mute": "false"}, {"src": ""}, {"src": "."}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                edit.plan({"clips": [self.clip | override]}, self.root, 120)
        with self.assertRaises(FileNotFoundError):
            edit.plan({"clips": [dict(self.clip, src="gone.mp4")]}, self.root, 120)
        for bad in (None, [], {}, [None], [{}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit.plan({"clips": bad}, self.root, 120)
        for bad in (0, 721, -18, "720", 720.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit.plan({"clips": [self.clip], "width": bad}, self.root, 120)

    def test_subtitle_mapping_reused_clip_and_global_cues(self):
        edl = {"clips": [dict(self.clip, subs=[[1.1, 2.3, "周一"]]),
                         dict(self.clip, gain=-2.5, subs=[[0.5, 1.7, "零"]])],
               "subs": [[2, 4.5, "全片\n字幕"]]}
        _, _, _, graph, (srt, ass) = edit.plan(edl, self.root, 240)
        self.assertIn("00:00:00,500 --> 00:00:01,500\n周一", srt)
        self.assertIn("00:00:05,000 --> 00:00:06,000\n零", srt)
        self.assertIn("0:00:02.00,0:00:04.50", ass)
        self.assertIn(r"全片\N字幕", ass)
        self.assertIn("volume=-2.500000dB", graph)
        self.assertIn("atempo=1.200000", graph)
        self.assertIn("atrim=end_sample=480000", graph)

    def test_cues_require_valid_ranges_and_cannot_overlap(self):
        for bad in ([[0, 2, "outside"]], [[1, 1, "length"]], [[1, 2, "a"], [1.5, 3, "b"]],
                    [[1, 1.001, "rounds to zero"]], [[1, 2, "  "]], [[1, 2, 3]], [[0, 1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit.plan({"clips": [dict(self.clip, subs=bad)]}, self.root, 120)
        with self.assertRaises(ValueError):
            edit.plan({"clips": [self.clip], "subs": [[4, 5.001, "late"]]}, self.root, 120)

    def test_no_audio_requires_explicit_mute(self):
        self.probe.return_value = (self.probe.return_value[0], None, 8)
        with self.assertRaisesRegex(ValueError, "no audio"):
            edit.plan({"clips": [self.clip]}, self.root, 120)
        graph = edit.plan({"clips": [dict(self.clip, mute=True)]}, self.root, 120)[3]
        self.assertIn("anullsrc=", graph)

    def test_fit_preserves_wide_content_and_handles_rotation(self):
        def fit(w, h, mode="auto", **kwargs):
            return edit.fit_filter(dict(width=w, height=h, **kwargs), 720, 1280, mode)

        self.assertIn("crop=", fit(832, 1440))
        self.assertIn("pad=", fit(1920, 1080))
        self.assertIn("pad=", fit(832, 1440, "pad"))
        self.assertIn("crop=", fit(1920, 1080, "crop"))
        self.assertIn("scale=720:1280", fit(1920, 1080, side_data_list=[{"rotation": -90}]))
        self.assertIn("scale=720:1280", fit(1440, 1280, sample_aspect_ratio="1:2"))

    def test_audio_tempo_uses_safe_factor_chain(self):
        for rate in (.0625, .64, 1, 1.12, 2.05, 16):
            factors = [float(v.split("=")[1]) for v in edit.tempo(rate)]
            self.assertTrue(all(.5 <= f <= 2 for f in factors))
            self.assertAlmostEqual(math.prod(factors), rate)


class OutputSafetyTests(Workspace):
    def test_name_is_a_leaf_on_windows_and_posix(self):
        for bad in ("", ".", "..", "../above", "sub/f", r"sub\f", r"C:\x", "C:stream", "CON", "nul.a",
                    "COM1", "LPT9", "ending.", "bad ", "line\nbreak", "nul\0byte"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edit.destinations(self.output, bad)
        paths = edit.destinations(self.output, "试拍 01")
        self.assertEqual([p.name for p in paths], ["试拍 01.mp4", "试拍 01-clean.mp4", "试拍 01.srt"])
        self.assertTrue(all(p.parent == self.output.resolve() for p in paths))

    def test_never_overwrites_existing_output_including_sidecars(self):
        self.output.mkdir()
        for path in edit.destinations(self.output, edit.NAME):
            path.write_bytes(b"existing")
            with self.subTest(path=path), self.assertRaises(FileExistsError):
                edit.destinations(self.output, edit.NAME)
            self.assertEqual(path.read_bytes(), b"existing")
            path.unlink()

    def test_race_during_publish_preserves_foreign_file_and_rolls_back(self):
        self.output.mkdir()
        paths = edit.destinations(self.output, "render")
        staging = [self.root / p.name for p in paths]
        for file in staging:
            file.write_bytes(b"staged")
        paths[1].write_bytes(b"late writer")
        with self.assertRaises(FileExistsError):
            edit.publish(staging, paths)
        self.assertFalse(paths[0].exists())
        self.assertFalse(paths[2].exists())
        self.assertEqual(paths[1].read_bytes(), b"late writer")


@unittest.skipUnless(shutil.which(str(edit.FF)) and shutil.which(str(edit.PROBE)), "Needs ffmpeg + ffprobe")
class CpuIntegrationTests(Workspace):
    def setUp(self):
        super().setUp()
        self.src = self.root / "test clip.mp4"
        subprocess.run([edit.FF, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=90x160:r=30:d=5",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=5",
                        "-threads", "2", "-c:v", "libx264", "-c:a", "aac", self.src], check=True)

    def test_default_720_frames_both_versions_and_srt(self):
        self.write({"width": 90, "clips": [{"src": self.src.name, "frames": 120}] * 6,
                    "subs": [[1, 2, "Flow"], [27.5, 30, "End"]]})
        self.run_cli("--test")
        self.assertFalse(self.output.exists())
        self.run_cli()
        self.assertIn("720 frames", self.log.getvalue())
        videos = sorted(self.output.glob("*.mp4"))
        self.assertEqual(len(videos), 2)
        for path in videos:
            video, audio, duration = edit.inspect(path, decode=True)
            self.assertEqual((int(video["nb_read_frames"]), video["avg_frame_rate"]), (720, "24/1"))
            self.assertEqual((duration, float(audio["duration"])), (30, 30))
            self.assertEqual((audio["channels"], int(audio["sample_rate"])), (2, 48000))
        srt = (self.output / (edit.NAME + ".srt")).read_text(encoding="utf-8-sig")
        self.assertIn("00:00:27,500 --> 00:00:30,000\nEnd", srt)
        self.assertNotEqual(videos[0].read_bytes(), videos[1].read_bytes())
        audio = [subprocess.check_output([edit.FF, "-v", "error", "-i", path, "-vn", "-c:a", "copy",
                                         "-f", "hash", "-"]) for path in videos]
        self.assertEqual(audio[0], audio[1])

    def test_variable_length_preserves_tone_and_publishes_only_verified_files(self):
        self.write({"clips": [{"src": self.src.name, "in": .5, "out": 3.5, "frames": 37}]})
        args = ["--width", "90", "--name", "短片", "--frames", "37"]
        with patch.object(edit, "verify", side_effect=ValueError("bad decode")):
            with self.assertRaisesRegex(ValueError, "bad decode"):
                edit.conform(self.timeline, self.output, frames=37, width=90)
        self.assertFalse(list(self.output.iterdir()))
        self.run_cli(*args)
        path = self.output / "短片.mp4"
        video, _, duration = edit.inspect(path, decode=True)
        self.assertEqual(int(video["nb_read_frames"]), 37)
        self.assertAlmostEqual(duration, 37 / 24, delta=.001)
        # Measure positive zero crossings on the centre second, away from edit fades.
        raw = subprocess.check_output([edit.FF, "-v", "error", "-ss", "0.25", "-i", path,
                                       "-t", "1", "-vn", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"])
        samples = array.array("h", raw)
        if sys.byteorder == "big":
            samples.byteswap()
        hz = sum(x <= 0 < y for x, y in zip(samples, samples[1:]))
        self.assertAlmostEqual(hz, 440, delta=3)


class ProEditorialUnitTests(Workspace):
    def test_multi_aspect_dimensions_and_scope_modes(self):
        self.assertEqual(edit.resolve_dimensions({}), (720, 1280, "9:16", 0))
        self.assertEqual(edit.resolve_dimensions({"aspect_ratio": "16:9"}), (1920, 1080, "16:9", 0))
        self.assertEqual(edit.resolve_dimensions({"aspect_ratio": "16:9", "width": 1280}), (1280, 720, "16:9", 0))
        self.assertEqual(edit.resolve_dimensions({"aspect_ratio": "2.39:1"}), (1920, 804, "2.39:1", 0))
        w, h, ar, lb = edit.resolve_dimensions({"aspect_ratio": "2.39:1", "scope_mode": "letterbox"})
        self.assertEqual((w, h, ar), (1920, 1080, "2.39:1"))
        self.assertEqual(lb, 138)
        self.assertEqual(edit.resolve_dimensions({"aspect_ratio": "4:5"}), (1080, 1350, "4:5", 0))
        self.assertEqual(edit.resolve_dimensions({"aspect_ratio": "1:1"}), (1080, 1080, "1:1", 0))

    def test_cinema_and_safe_zone_subtitle_presets(self):
        _, ass_legacy = edit.captions([(0, 24, "旧版")], 48, style="legacy", aspect_ratio="9:16")
        self.assertIn("Microsoft YaHei", ass_legacy)
        self.assertIn(",208,1", ass_legacy)

        _, ass_dy = edit.captions([(0, 24, "安全区测试")], 48, style="douyin_safe_9x16", aspect_ratio="9:16")
        self.assertIn("PlayResY: 1440", ass_dy)
        self.assertIn("Microsoft YaHei", ass_dy)
        # Extract MarginV from Style line (22nd comma-separated field, 0-indexed 21)
        style_line = next(ln for ln in ass_dy.splitlines() if ln.startswith("Style: Spoken,"))
        margin_v = int(style_line.split(",")[21])
        self.assertGreaterEqual(margin_v, 320)

        _, ass_serif = edit.captions([(0, 24, "电影衬线")], 48, style="cinema_serif", aspect_ratio="16:9")
        self.assertTrue("STZhongsong" in ass_serif or "Noto Serif SC" in ass_serif)
        self.assertIn("PlayResX: 1920", ass_serif)

        _, ass_sans = edit.captions([(0, 24, "商业无衬线")], 48, style="commercial_sans", aspect_ratio="16:9")
        self.assertIn("Microsoft YaHei", ass_sans)

        _, ass_custom = edit.captions([(0, 24, "自定义字体")], 48, style="douyin_safe_9x16", aspect_ratio="9:16", font_override="Noto Sans SC")
        self.assertIn("Noto Sans SC", ass_custom)

    def test_crop_box_and_transitions_plan_math(self):
        (self.root / "a.mp4").touch()
        info = (
            {
                "width": 720, "height": 1280, "duration": "8.0",
                "color_space": "smpte170m", "color_transfer": "iec61966-2-1",
                "color_primaries": "bt709", "color_range": "tv",
            },
            {"channels": 2},
            8.0,
        )
        with patch.object(edit, "inspect", return_value=info):
            edl = {
                "aspect_ratio": "16:9",
                "width": 640,
                "clips": [
                    {"id": "S01", "src": "a.mp4", "in": 0.0, "out": 2.0, "frames": 48, "crop_box": [0.1, 0.1, 0.8, 0.8], "fade_in_frames": 6},
                    {"id": "S02", "src": "a.mp4", "in": 1.0, "out": 3.0, "frames": 48, "transition_in": {"type": "dissolve", "frames": 12}, "fade_out_frames": 6},
                ],
            }
            # Net frames = 48 + 48 - 12 = 84
            res = edit.build_edit_plan(edl, self.root, 84, aspect_ratio="16:9", verbose=False)
            self.assertEqual((res["width"], res["height"], res["total_frames"]), (640, 360, 84))
            self.assertIn("xfade=transition=fade", res["graph"])
            self.assertIn("crop=576:1024:72:128", res["graph"])
            self.assertIn("fade=t=in:s=0:n=6", res["graph"])
            self.assertIn("fade=t=out:s=42:n=6", res["graph"])
            self.assertIn("zscale=min=170m:tin=iec61966-2-1", res["graph"])
            self.assertEqual(res["clip_records"][1]["timeline_in_frames"], 36)


@unittest.skipUnless(shutil.which(str(edit.FF)) and shutil.which(str(edit.PROBE)), "Needs ffmpeg + ffprobe")
class ProProfileIntegrationTests(Workspace):
    def _make_hybrid_clip(self, path: Path, color: str, freq: float, gain_db: float, dur: float = 3.0, size: str = "180x320"):
        lin = 10.0 ** (gain_db / 20.0)
        expr = f"{lin:.6f}*sin(2*PI*{freq}*t)+0.001*random(0)"
        subprocess.run(
            [
                edit.FF, "-hide_banner", "-nostdin", "-y", "-v", "error",
                "-f", "lavfi", "-i", f"color=c={color}:s={size}:r=24:d={dur}",
                "-f", "lavfi", "-i", f"aevalsrc={expr}|{expr}:s=48000:d={dur}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-color_range", "tv", "-colorspace", "smpte170m", "-color_trc", "iec61966-2-1", "-color_primaries", "bt709",
                "-c:a", "aac", "-b:a", "192k", str(path),
            ],
            check=True,
        )

    def test_pro_profile_e2e_bt709_cdl_optics_4stem_slates_and_edit_ir(self):
        from PIL import Image
        import xml.etree.ElementTree as ET

        c1 = self.root / "shot1.mp4"
        c2 = self.root / "shot2.mp4"
        # Simulate Flow's hybrid color tags + exposure/WB drift + 16 LU loudness swing
        self._make_hybrid_clip(c1, "0x384452", 380.0, -30.0, dur=3.0)
        self._make_hybrid_clip(c2, "0x9A8668", 520.0, -14.0, dur=3.0)

        # BGM & SFX WAVs + crisp brand logo PNG
        bgm = self.root / "bgm.wav"
        sfx = self.root / "sfx.wav"
        subprocess.run([edit.FF, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=220:r=48000:d=6", "-ac", "2", "-c:a", "pcm_s24le", str(bgm)], check=True)
        subprocess.run([edit.FF, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=1400:r=48000:d=0.25", "-ac", "2", "-c:a", "pcm_s24le", str(sfx)], check=True)
        logo = self.root / "logo.png"
        Image.new("RGBA", (64, 64), (212, 175, 55, 255)).save(logo)

        edl = {
            "width": 180,
            "total_frames": 84,  # 48 + 48 - 12 dissolve = 84 editorial frames
            "clips": [
                {
                    "id": "S01", "scene_id": "SC01", "src": c1.name, "in": 0.5, "out": 2.5, "frames": 48,
                    "subs": [[0.8, 2.0, "商业质感测试", "女主"]],
                },
                {
                    "id": "S02", "scene_id": "SC01", "src": c2.name, "in": 0.5, "out": 2.5, "frames": 48,
                    "transition_in": {"type": "dissolve", "frames": 12},
                    "j_cut_s": 0.25,
                    "subs": [[1.0, 2.2, "电影级后期交付"]],
                },
            ],
            "post": {
                "color_match": "auto",
                "optical_preset": "commercial_warm_lifestyle",
                "clean_veo": True,
                "audio_profile": "commercial_web",
                "bgm": {"path": bgm.name, "duck_db": -6.0},
                "sfx": [{"path": sfx.name, "name": "hit", "at_frame": 24, "gain_db": -6.0}],
                "audio_vacuum": [{"start_s": 2.2, "end_s": 2.7, "depth_db": -60.0}],
                "title_card": {"title": "测试样片", "subtitle": "PRO POST", "frames": 24, "logo_path": logo.name},
                "end_card": {"title": "品牌呈现", "cta": "立即体验", "frames": 24},
            },
        }
        self.write(edl)
        self.run_cli("--profile", "pro", "--name", "ProDemo")

        # Expected final total frames: 24 (title) + 84 (editorial) + 24 (end) = 132 frames
        master = self.output / "ProDemo.mp4"
        clean = self.output / "ProDemo-clean.mp4"
        ir_path = self.output / "ProDemo.edit_ir.json"
        cdl_path = self.output / "ProDemo.cdl"
        ass_path = self.output / "ProDemo.ass"
        for p in (master, clean, ir_path, cdl_path, ass_path, self.output / "ProDemo.srt"):
            self.assertTrue(p.is_file(), f"Missing output: {p}")

        for vid in (master, clean):
            v, a, dur = edit.inspect(vid, decode=True)
            self.assertEqual((v["width"], v["height"], int(v["nb_read_frames"]), v["avg_frame_rate"]), (180, 320, 132, "24/1"))
            self.assertEqual((v["color_space"], v["color_transfer"], v["color_primaries"], v["color_range"]),
                             ("bt709", "bt709", "bt709", "tv"))
            self.assertEqual((a["channels"], int(a["sample_rate"])), (2, 48000))
            self.assertAlmostEqual(dur, 132 / 24, delta=0.002)

        # Master vs clean differ (subtitles burned on master only) and AAC streams are bit-identical
        self.assertNotEqual(master.read_bytes(), clean.read_bytes())
        hashes = [
            subprocess.check_output([edit.FF, "-v", "error", "-i", str(p), "-vn", "-c:a", "copy", "-f", "hash", "-"])
            for p in (master, clean)
        ]
        self.assertEqual(hashes[0], hashes[1])

        # Verify actual delivered MP4 AAC stream passes EBU R128 I +/-0.5 LU and True Peak <= -1.0 dBTP
        import flow_audio_post as audio_post
        mp4_eb = audio_post.measure_ebur128(str(edit.FF), master)
        self.assertAlmostEqual(mp4_eb["integrated_lufs"], -14.0, delta=0.5)
        self.assertLessEqual(mp4_eb["true_peak_dbtp"], -1.0)

        # Verify ASC CDL XML is valid v1.01
        root = ET.fromstring(cdl_path.read_text(encoding="utf-8"))
        self.assertIn("urn:ASC:CDL:v1.01", root.tag)

        # Verify canonical flow_edit_ir.v1 contract & every referenced file exists on disk
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        self.assertEqual(ir["schema_version"], "flow_edit_ir.v1")
        self.assertEqual((ir["width"], ir["height"], ir["aspect_ratio"], ir["total_frames"]), (180, 320, "9:16", 132))
        self.assertEqual(ir["optical_preset"], "commercial_warm_lifestyle")
        self.assertEqual(ir["audio_profile"], "commercial_web")
        self.assertAlmostEqual(ir["ebur128"]["integrated_lufs"], -14.0, delta=0.5)
        self.assertLessEqual(ir["ebur128"]["true_peak_dbtp"], -0.98)
        self.assertEqual(len(ir["clips"]), 4)  # TITLE_CARD, S01, S02, END_CARD
        self.assertEqual(len(ir["audio_vacuums"]), 1)

        for key in ("master_mp4", "clean_mp4", "srt_path", "ass_path", "master_wav", "me_wav"):
            self.assertTrue(Path(ir["outputs"][key]).is_file(), f"Missing outputs.{key}")
        for stem_key in ("A1_dialogue", "A2_sfx", "A3_roomtone", "A4_music"):
            self.assertTrue(Path(ir["outputs"]["stems"][stem_key]).is_file(), f"Missing stem {stem_key}")
        for clip in ir["clips"]:
            self.assertTrue(Path(clip["source_path"]).is_file(), f"Missing clip source {clip['source_path']}")
        for ev in ir["audio_events"]:
            self.assertTrue(Path(ev["path"]).is_file(), f"Missing audio_event path {ev['path']}")

    def test_16x9_video_override_and_dip_to_black(self):
        c_main = self.root / "main16.mp4"
        c_broll = self.root / "broll16.mp4"
        self._make_hybrid_clip(c_main, "0x305070", 440.0, -18.0, dur=3.0, size="320x180")
        self._make_hybrid_clip(c_broll, "0x705030", 900.0, -18.0, dur=3.0, size="320x180")
        edl = {
            "aspect_ratio": "16:9",
            "width": 320,
            "total_frames": 84,
            "clips": [
                {
                    "id": "S01", "src": c_main.name, "in": 0.0, "out": 2.0, "frames": 48,
                    "video_override": {"src": c_broll.name, "in": 0.25, "out": 2.25},
                    "subs": [[0.2, 1.5, "16比9横屏广告"]],
                },
                {
                    "id": "S02", "src": c_main.name, "in": 0.5, "out": 2.5, "frames": 48,
                    "transition_in": {"type": "dip_to_black", "frames": 12},
                },
            ],
        }
        self.write(edl)
        self.run_cli("--profile", "pro", "--optical-preset", "commercial_clean_luxury", "--name", "WideAd")
        out_mp4 = self.output / "WideAd.mp4"
        v, _, _ = edit.inspect(out_mp4, decode=True)
        self.assertEqual((v["width"], v["height"], int(v["nb_read_frames"])), (320, 180, 84))
        self.assertEqual((v["color_space"], v["color_transfer"], v["color_primaries"], v["color_range"]),
                         ("bt709", "bt709", "bt709", "tv"))
        ass_text = (self.output / "WideAd.ass").read_text(encoding="utf-8-sig")
        self.assertIn("Microsoft YaHei", ass_text)
        self.assertIn("PlayResX: 1920", ass_text)


if __name__ == "__main__":
    unittest.main()
