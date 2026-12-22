"""Unit and CPU FFmpeg integration tests for flow_nle_export.py and flow_delivery_qa.py."""
from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import flow_delivery_qa as dqa
import flow_nle_export as nle

HAS_FFMPEG = bool(shutil.which(str(dqa.FFMPEG)) and shutil.which(str(dqa.FFPROBE)))


def _run_ff(*args: str | Path) -> None:
    subprocess.run(
        [str(dqa.FFMPEG), "-hide_banner", "-nostdin", "-v", "error", "-y", *[str(a) for a in args]],
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _make_bt709_clip(
    path: Path,
    *,
    width: int = 180,
    height: int = 320,
    seconds: float = 2.0,
    color: str = "0x385068",
    freq: int = 440,
    gain_db: float = -14.0,
    broken_bt601: bool = False,
) -> Path:
    vf = (
        f"drawbox=x=20:y=40:w={width - 40}:h={height // 3}:color=0xd8a880@0.9:t=fill,"
        f"drawbox=x=30:y={height // 2}:w={width - 60}:h=30:color=0xf0ece0@0.95:t=fill,"
        "format=yuv420p"
    )
    if broken_bt601:
        color_args = [
            "-colorspace", "smpte170m", "-color_primaries", "bt709",
            "-color_trc", "iec61966-2-1", "-color_range", "tv",
        ]
    else:
        color_args = [
            "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv",
        ]
    _run_ff(
        "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:r=24:d={seconds}",
        "-f", "lavfi", "-i", f"sine=f={freq}:r=48000:d={seconds},aformat=channel_layouts=stereo,volume={gain_db}dB",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-r", "24", "-fps_mode", "cfr", *color_args,
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        path,
    )
    return path


def _make_wav(path: Path, seconds: float = 6.0, freq: int = 440, gain_db: float = -18.0) -> Path:
    _run_ff(
        "-f", "lavfi", "-i",
        f"sine=f={freq}:r=48000:d={seconds},aformat=channel_layouts=stereo,volume={gain_db}dB",
        "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2",
        path,
    )
    return path


class TestNleHelpers(unittest.TestCase):
    def test_uri_roundtrip_with_spaces_and_cjk(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "多谢小公子" / "shot 01.mp4"
            p.parent.mkdir(parents=True)
            p.write_bytes(b"ok")
            uri = nle.path_to_file_uri(p)
            self.assertTrue(uri.startswith("file:///"))
            self.assertNotIn(" ", uri)
            self.assertEqual(nle.file_uri_to_path(uri).resolve(), p.resolve())

    def test_fcpxml_rational_time_and_alignment(self):
        self.assertEqual(nle.fcpxml_frame_duration(24), "100/2400s")
        self.assertEqual(nle.frames_to_fcpxml_time(0, 24), "0s")
        self.assertEqual(nle.frames_to_fcpxml_time(36, 24), "3600/2400s")
        self.assertTrue(nle.is_frame_aligned(nle.parse_fcpxml_time("3600/2400s"), 24))
        self.assertFalse(nle.is_frame_aligned(nle.parse_fcpxml_time("1/100s"), 24))

    def test_smpte_roundtrip(self):
        for frames in (0, 1, 23, 24, 720, 3600 * 24 + 59 * 24 + 17):
            tc = nle.frames_to_smpte(frames, 24)
            self.assertEqual(nle.smpte_to_frames(tc, 24), frames)

    def test_audio_lane_collision_spills_preserving_role(self):
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"0")
            ir = {
                "total_frames": 96,
                "audio_events": [
                    {"lane": -1, "role": "dialogue", "name": "D1", "path": str(wav),
                     "timeline_in_frames": 0, "src_in_frames": 0, "duration_frames": 54},
                    # Overlaps D1 by 12 frames (J/L crossfade overlap on lane -1)
                    {"lane": -1, "role": "dialogue", "name": "D2", "path": str(wav),
                     "timeline_in_frames": 42, "src_in_frames": 0, "duration_frames": 54},
                    {"lane": -4, "role": "music", "name": "BGM", "path": str(wav),
                     "timeline_in_frames": 0, "src_in_frames": 0, "duration_frames": 96},
                ],
            }
            events = nle._collect_audio_events(ir, Path(tmp))
            by_name = {e["name"]: e for e in events}
            self.assertEqual(by_name["D1"]["lane"], -1)
            self.assertNotEqual(by_name["D2"]["lane"], -1)
            self.assertLess(by_name["D2"]["lane"], -4)
            self.assertEqual(by_name["D2"]["role"], "dialogue")
            self.assertEqual(by_name["BGM"]["lane"], -4)


@unittest.skipUnless(HAS_FFMPEG, "Needs ffmpeg + ffprobe")
class TestNleAndDeliveryQaIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _build_synthetic_project(self, *, subtitle_margin_v: int = 340, broken_master_color: bool = False,
                                 inject_cut_dropout: bool = False) -> tuple[Path, Path]:
        """Build a 3-clip (144f / 6.0s) 9:16 synthetic commercial project + baseline."""
        w, h, fps = 180, 320, 24
        s1 = _make_bt709_clip(self.root / "S01 镜头.mp4", width=w, height=h, seconds=2.5, color="0x26384a", freq=330, gain_db=-24.0)
        s2 = _make_bt709_clip(self.root / "S02.mp4", width=w, height=h, seconds=2.5, color="0x304558", freq=440, gain_db=-14.0)
        s3 = _make_bt709_clip(self.root / "S03.mp4", width=w, height=h, seconds=2.5, color="0x2a3e50", freq=520, gain_db=-19.0)

        stems_dir = self.root / "stems"
        stems_dir.mkdir()
        a1 = _make_wav(stems_dir / "A1_dialogue.wav", seconds=6.0, freq=440, gain_db=-16.0)
        a2 = _make_wav(stems_dir / "A2_sfx.wav", seconds=6.0, freq=880, gain_db=-30.0)
        a3 = _make_wav(stems_dir / "A3_roomtone.wav", seconds=6.0, freq=120, gain_db=-38.0)
        a4 = _make_wav(stems_dir / "A4_music.wav", seconds=6.0, freq=220, gain_db=-24.0)
        me_wav = _make_wav(stems_dir / "me_mix.wav", seconds=6.0, freq=220, gain_db=-22.0)

        # Master 6.0s audio normalized precisely to -14 LUFS / -1.5 dBTP (optionally injecting legacy 7.5ms fade-to-silence cut dropout)
        master_wav = stems_dir / "master_mix.wav"
        if inject_cut_dropout:
            _run_ff(
                "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2.0",
                "-f", "lavfi", "-i", "sine=f=440:r=48000:d=4.0",
                "-filter_complex",
                "[0:a]aformat=channel_layouts=stereo,afade=t=out:st=1.9925:d=0.0075:curve=qsin[a0];"
                "[1:a]aformat=channel_layouts=stereo,afade=t=in:st=0:d=0.0075:curve=qsin[a1];"
                "[a0][a1]concat=n=2:v=0:a=1,volume=-11dB[a]",
                "-map", "[a]",
                "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2",
                master_wav,
            )
        else:
            a_filter = "aformat=channel_layouts=stereo,loudnorm=I=-14.0:TP=-1.5:LRA=7:print_format=none,aresample=48000"
            _run_ff(
                "-f", "lavfi", "-i", "sine=f=440:r=48000:d=6.0",
                "-af", a_filter,
                "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2",
                master_wav,
            )

        # Build clean_mp4 (144 frames = 6.0s)
        clean_mp4 = self.root / "ProSpot-clean.mp4"
        if broken_master_color:
            setparams = "setparams=colorspace=smpte170m:color_primaries=bt709:color_trc=iec61966-2-1:range=tv"
            color_flags = ["-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv"]
        else:
            setparams = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
            color_flags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
        _run_ff(
            "-i", s1, "-i", s2, "-i", s3, "-i", master_wav,
            "-filter_complex",
            "[0:v]trim=end_frame=48,setpts=N/24/TB[v0];"
            "[1:v]trim=end_frame=48,setpts=N/24/TB[v1];"
            "[2:v]trim=end_frame=48,setpts=N/24/TB[v2];"
            f"[v0][v1][v2]concat=n=3:v=1:a=0,fps=24,format=yuv420p,{setparams}[v]",
            "-map", "[v]", "-map", "3:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-r", "24", "-fps_mode", "cfr", *color_flags,
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest",
            clean_mp4,
        )

        # Build ASS + SRT + burned master_mp4
        ass_path = self.root / "ProSpot.ass"
        srt_path = self.root / "ProSpot.srt"
        ass_text = (
            "[Script Info]\nScriptType: v4.00+\nPlayResX: 810\nPlayResY: 1440\n"
            "WrapStyle: 2\nScaledBorderAndShadow: yes\nYCbCr Matrix: TV.709\n\n"
            "[V4+ Styles]\n"
            "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
            "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
            "Alignment,MarginL,MarginR,MarginV,Encoding\n"
            f"Style: Spoken,Microsoft YaHei,54,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,2,30,30,{subtitle_margin_v},1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:00.50,0:00:01.80,Spoken,,0,0,0,,商业大片首镜测试\n"
            "Dialogue: 0,0:00:02.50,0:00:04.00,Spoken,,0,0,0,,镜头衔接测试🎬\n"
        )
        ass_path.write_text(ass_text, encoding="utf-8-sig")
        srt_path.write_text(
            "1\n00:00:00,500 --> 00:00:01,800\n商业大片首镜测试\n\n"
            "2\n00:00:02,500 --> 00:00:04,000\n镜头衔接测试🎬\n\n",
            encoding="utf-8-sig",
        )
        master_mp4 = self.root / "ProSpot.mp4"
        subprocess.run(
            [
                str(dqa.FFMPEG), "-hide_banner", "-nostdin", "-v", "error", "-y",
                "-i", str(clean_mp4),
                "-vf", f"ass=ProSpot.ass,{setparams}",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
                "-r", "24", "-fps_mode", "cfr", *color_flags,
                "-c:a", "copy", str(master_mp4),
            ],
            cwd=self.root,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        # Build legacy broken baseline MP4 (smpte170m + -21 LUFS + legacy 7.5ms fade-to-silence cut dropout at 2.0s)
        baseline_mp4 = self.root / "baseline_legacy.mp4"
        _run_ff(
            "-f", "lavfi", "-i", f"color=c=0x706050:s={w}x{h}:r=24:d=6.0",
            "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2.0",
            "-f", "lavfi", "-i", "sine=f=440:r=48000:d=4.0",
            "-filter_complex",
            "[0:v]setparams=colorspace=smpte170m:color_primaries=bt709:color_trc=iec61966-2-1:range=tv[v];"
            "[1:a]aformat=channel_layouts=stereo,afade=t=out:st=1.9925:d=0.0075:curve=qsin[a0];"
            "[2:a]aformat=channel_layouts=stereo,afade=t=in:st=0:d=0.0075:curve=qsin[a1];"
            "[a0][a1]concat=n=2:v=0:a=1,volume=+2dB[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-colorspace", "smpte170m", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            baseline_mp4,
        )

        # Dummy CDL & LUT
        cdl_path = self.root / "ProSpot.cdl"
        cdl_path.write_text('<ColorDecisionList xmlns="urn:ASC:CDL:v1.01"/>\n', encoding="utf-8")
        lut_path = self.root / "commercial_warm_lifestyle.cube"
        lut_path.write_text("LUT_3D_SIZE 2\n0 0 0\n", encoding="utf-8")

        edit_ir = {
            "schema_version": "flow_edit_ir.v1",
            "project_name": "ProSpot_测试",
            "fps": fps,
            "width": w,
            "height": h,
            "aspect_ratio": "9:16",
            "total_frames": 144,
            "duration_s": 6.0,
            "profile": "pro",
            "optical_preset": "commercial_warm_lifestyle",
            "lut_path": str(lut_path),
            "cdl_path": str(cdl_path),
            "audio_profile": "commercial_web",
            "target_lufs": -14.0,
            "target_tp_dbtp": -1.0,
            "outputs": {
                "master_mp4": str(master_mp4),
                "clean_mp4": str(clean_mp4),
                "srt_path": str(srt_path),
                "ass_path": str(ass_path),
                "master_wav": str(master_wav),
                "me_wav": str(me_wav),
                "stems": {
                    "A1_dialogue": str(a1),
                    "A2_sfx": str(a2),
                    "A3_roomtone": str(a3),
                    "A4_music": str(a4),
                },
            },
            "clips": [
                {
                    "index": 0, "id": "S01", "scene_id": "SC01",
                    "source_path": str(s1), "conformed_path": str(s1),
                    "src_in_frames": 6, "src_out_frames": 54,
                    "timeline_in_frames": 0, "timeline_duration_frames": 48,
                    "speed": 1.0, "transition_in": "cut", "j_cut_frames": 0, "l_cut_frames": 8,
                    "cdl": {"slope": [1.02, 1.0, 0.98], "offset": [-0.01, -0.01, -0.01], "power": [1.0, 1.0, 1.0], "saturation": 1.0},
                },
                {
                    "index": 1, "id": "S02", "scene_id": "SC01",
                    "source_path": str(s2), "conformed_path": str(s2),
                    "src_in_frames": 0, "src_out_frames": 48,
                    "timeline_in_frames": 48, "timeline_duration_frames": 48,
                    "speed": 1.0, "transition_in": "cut", "j_cut_frames": 6, "l_cut_frames": 0,
                    "cdl": {"slope": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "saturation": 1.0},
                },
                {
                    "index": 2, "id": "S03", "scene_id": "SC02",
                    "source_path": str(s3), "conformed_path": str(s3),
                    "src_in_frames": 0, "src_out_frames": 48,
                    "timeline_in_frames": 96, "timeline_duration_frames": 48,
                    "speed": 1.0, "transition_in": "dissolve", "j_cut_frames": 0, "l_cut_frames": 0,
                    "cdl": {"slope": [0.99, 1.0, 1.01], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "saturation": 1.0},
                },
            ],
            "audio_events": [
                # Overlapping J/L dialogue clips on base lane -1 -> validator must see clean spill & 0 collisions
                {"lane": -1, "role": "dialogue", "name": "S01_dlg", "path": str(a1), "timeline_in_frames": 0, "src_in_frames": 0, "duration_frames": 56},
                {"lane": -1, "role": "dialogue", "name": "S02_dlg", "path": str(a1), "timeline_in_frames": 42, "src_in_frames": 42, "duration_frames": 54},
                {"lane": -1, "role": "dialogue", "name": "S03_dlg", "path": str(a1), "timeline_in_frames": 96, "src_in_frames": 96, "duration_frames": 48},
                {"lane": -2, "role": "effects", "name": "SFX_whoosh", "path": str(a2), "timeline_in_frames": 44, "src_in_frames": 0, "duration_frames": 12},
                {"lane": -3, "role": "effects.roomtone", "name": "A3_roomtone", "path": str(a3), "timeline_in_frames": 0, "src_in_frames": 0, "duration_frames": 144},
                {"lane": -4, "role": "music", "name": "A4_music", "path": str(a4), "timeline_in_frames": 0, "src_in_frames": 0, "duration_frames": 144},
            ],
            "subtitles": [
                {"index": 1, "start_s": 0.5, "end_s": 1.8, "text": "商业大片首镜测试", "speaker": "A"},
                {"index": 2, "start_s": 2.5, "end_s": 4.0, "text": "镜头衔接测试🎬", "speaker": "B"},
            ],
            "markers": [
                {"frame": 0, "name": "ACT1_OPEN", "note": "Opening beat"},
                {"frame": 48, "name": "J_CUT_HOOK", "note": "Dialogue pre-lap"},
                {"frame": 96, "name": "ACT2_TURN", "note": "Scene switch"},
            ],
        }
        ir_path = self.root / "ProSpot.edit_ir.json"
        ir_path.write_text(json.dumps(edit_ir, ensure_ascii=False, indent=2), encoding="utf-8")
        return ir_path, baseline_mp4

    def test_nle_export_all_formats_and_validation(self):
        ir_path, _ = self._build_synthetic_project()
        nle_dir = self.root / "nle_out"
        rc = nle.main(["--edit-ir", str(ir_path), "--out-dir", str(nle_dir), "--validate"])
        self.assertEqual(rc, 0)

        # Verify FCPXML 1.10 details including parent-local J-cut offset and media-rep
        fcpxml_path = nle_dir / "ProSpot_测试.fcpxml"
        self.assertTrue(fcpxml_path.is_file())
        raw_xml = fcpxml_path.read_text(encoding="utf-8")
        self.assertIn("<!DOCTYPE fcpxml>", raw_xml)
        root = ET.fromstring(raw_xml)
        self.assertEqual(root.attrib["version"], "1.10")
        assets = root.findall("./resources/asset")
        self.assertGreaterEqual(len(assets), 4)
        for a in assets:
            self.assertIsNotNone(a.find("media-rep"))

        # Check J-cut parent-local offset: S02_dlg starts at tl=42 inside S01 (tl_in=0, src_in=6) -> offset = 48 frames = 4800/2400s
        s01_clip = root.find("./library/event/project/sequence/spine/asset-clip[@name='S01']")
        self.assertIsNotNone(s01_clip)
        s02_dlg = s01_clip.find("asset-clip[@name='S02_dlg']")
        self.assertIsNotNone(s02_dlg)
        self.assertEqual(nle.parse_fcpxml_time(s02_dlg.attrib["offset"]), Fraction(48, 24))
        self.assertEqual(s02_dlg.attrib["role"], "dialogue")

        # Verify OTIO native structure
        otio_doc = json.loads((nle_dir / "ProSpot_测试.otio").read_text(encoding="utf-8"))
        self.assertEqual(otio_doc["OTIO_SCHEMA"], "Timeline.1")
        tracks = otio_doc["tracks"]["children"]
        self.assertEqual(tracks[0]["name"], "V1")
        self.assertGreaterEqual(len(tracks), 5)  # V1 + A1 + A1_sub + A2 + A3 + A4

        # Verify JianYing draft UTF-16 length for surrogate-pair emoji 🎬 (len=7 chars, 8 UTF-16 code units)
        jy = json.loads((nle_dir / "jianying_draft" / "draft_content.json").read_text(encoding="utf-8"))
        emoji_mat = next(m for m in jy["materials"]["texts"] if "🎬" in m["content"])
        payload = json.loads(emoji_mat["content"])
        self.assertEqual(payload["styles"][0]["range"], [0, 8])

        # Verify Resolve Finish Pack contents
        pack = nle_dir / "resolve_pack"
        self.assertTrue((pack / "IMPORT_GUIDE.md").is_file())
        self.assertTrue((pack / "ProSpot_测试.fcpxml").is_file())
        self.assertTrue((pack / "ProSpot_测试.otio").is_file())
        self.assertTrue((pack / "ProSpot_测试.srt").is_file())
        self.assertTrue((pack / "ProSpot.cdl").is_file())
        self.assertTrue((pack / "commercial_warm_lifestyle.cube").is_file())
        self.assertTrue((pack / "stems" / "A1_dialogue.wav").is_file())
        self.assertTrue((pack / "stems" / "me_mix.wav").is_file())

        # Negative validation test: corrupt FCPXML rational time & JianYing UTF-16 range
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        fcpxml_path.write_text(raw_xml.replace('duration="4800/2400s"', 'duration="1/100s"', 1), encoding="utf-8")
        bad_val = nle.validate_nle_exports(nle_dir, ir)
        self.assertFalse(bad_val["ok"])
        self.assertTrue(any("not frame-aligned" in e for e in bad_val["errors"]))

    def test_delivery_qa_pass_and_proof_sheets(self):
        ir_path, baseline_mp4 = self._build_synthetic_project(subtitle_margin_v=340)
        nle_dir = self.root / "nle"
        qa_dir = self.root / "qa"
        self.assertEqual(nle.main(["--edit-ir", str(ir_path), "--out-dir", str(nle_dir), "--validate"]), 0)

        rc = dqa.main([
            "--edit-ir", str(ir_path),
            "--out-dir", str(qa_dir),
            "--baseline", str(baseline_mp4),
            "--nle-dir", str(nle_dir),
        ])
        self.assertEqual(rc, 0)

        report = json.loads((qa_dir / "qc_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["container"]["color_space"], "bt709")
        self.assertEqual(report["container"]["color_range"], "tv")
        self.assertTrue(report["container"]["full_decode_ok"])
        self.assertAlmostEqual(report["audio"]["integrated_lufs"], -14.0, delta=0.5)
        self.assertLessEqual(report["audio"]["true_peak_dbtp"], -1.0)
        self.assertEqual(report["audio"]["cut_dropout_count"], 0)
        self.assertGreaterEqual(report["subtitles"]["subtitle_bottom_clearance_pct"], 21.0)
        self.assertTrue(report["nle_validation"]["ok"])

        # Baseline comparison must detect legacy smpte170m tags and cut dropout
        base = report["baseline_comparison"]
        self.assertIn("smpte170m", base["color_tags"])
        self.assertGreaterEqual(base["cut_dropouts"], 1)

        # Verify all 4 proof sheets exist and are valid non-blank images
        for key in ("before_after_100pct", "color_match_sheet", "junctions", "audio_timeline"):
            p = Path(report["proof_sheets"][key])
            self.assertTrue(p.is_file(), f"Missing proof sheet {key}")
            with Image.open(p) as im:
                self.assertGreater(im.width, 200)
                self.assertGreater(im.height, 200)
                self.assertGreater(float(np.std(np.asarray(im))), 5.0)
        self.assertTrue((qa_dir / "qc_report.md").is_file())

    def test_delivery_qa_catches_bt601_tags_cut_dropout_and_low_subtitle(self):
        ir_path, _ = self._build_synthetic_project(
            subtitle_margin_v=80,
            broken_master_color=True,
            inject_cut_dropout=True,
        )
        qa_dir = self.root / "qa_fail"
        rc = dqa.main(["--edit-ir", str(ir_path), "--out-dir", str(qa_dir)])
        self.assertEqual(rc, 1)
        report = json.loads((qa_dir / "qc_report.json").read_text(encoding="utf-8"))
        self.assertFalse(report["ok"])
        joined = "\n".join(report["errors"])
        self.assertIn("BT.709 color-tag violation", joined)
        self.assertGreaterEqual(report["audio"]["cut_dropout_count"], 1)
        self.assertIn("bottom clearance", joined)

    def test_bs1770_matches_ffmpeg_ebur128(self):
        wav = _make_wav(self.root / "tone.wav", seconds=2.0, freq=1000, gain_db=-16.0)
        pcm = dqa.decode_pcm_stereo_48k(wav)
        local_i = dqa.bs1770_integrated_lufs(pcm, 48000)
        ff_i = dqa.measure_ebur128(wav)["integrated_lufs"]
        self.assertIsNotNone(local_i)
        self.assertIsNotNone(ff_i)
        self.assertAlmostEqual(local_i, ff_i, delta=0.35)

    def test_16x9_landscape_stems_fallback_and_timemap(self):
        w, h = 320, 180
        clip = _make_bt709_clip(self.root / "wide.mp4", width=w, height=h, seconds=3.0, color="0x223344", gain_db=-14.0)
        stems = self.root / "stems16x9"
        stems.mkdir()
        a1 = _make_wav(stems / "A1_dialogue.wav", seconds=2.0, freq=440, gain_db=-16.0)
        a4 = _make_wav(stems / "A4_music.wav", seconds=2.0, freq=220, gain_db=-24.0)
        master_wav = stems / "master_mix.wav"
        _run_ff(
            "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2.0",
            "-af", "aformat=channel_layouts=stereo,loudnorm=I=-16.0:TP=-1.5:LRA=7:print_format=none,aresample=48000",
            "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2", master_wav,
        )
        master_mp4 = self.root / "WideMaster.mp4"
        _run_ff(
            "-i", clip, "-i", master_wav,
            "-filter_complex", "[0:v]trim=end_frame=48,setpts=N/24/TB,fps=24,format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv[v]",
            "-map", "[v]", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-r", "24", "-fps_mode", "cfr",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest",
            master_mp4,
        )
        ir = {
            "schema_version": "flow_edit_ir.v1",
            "project_name": "WideHero",
            "fps": 24, "width": w, "height": h, "aspect_ratio": "16:9",
            "total_frames": 48, "duration_s": 2.0,
            "profile": "pro", "optical_preset": "commercial_clean_luxury",
            "audio_profile": "cinema_streaming", "target_lufs": -16.0, "target_tp_dbtp": -1.5,
            "outputs": {
                "master_mp4": str(master_mp4),
                "master_wav": str(master_wav),
                "stems": {"A1_dialogue": str(a1), "A4_music": str(a4)},
            },
            # Speed 1.25 -> src 60f compressed into 48f triggers FCPXML <timeMap>
            "clips": [{
                "index": 0, "id": "W01", "scene_id": "SC01",
                "source_path": str(clip), "conformed_path": str(clip),
                "src_in_frames": 0, "src_out_frames": 60,
                "timeline_in_frames": 0, "timeline_duration_frames": 48,
                "speed": 1.25, "transition_in": "cut", "j_cut_frames": 0, "l_cut_frames": 0,
            }],
            "audio_events": [],  # tests automatic fallback to outputs.stems
            "subtitles": [],
            "markers": [],
        }
        ir_path = self.root / "WideHero.edit_ir.json"
        ir_path.write_text(json.dumps(ir, ensure_ascii=False, indent=2), encoding="utf-8")
        nle_dir = self.root / "wide_nle"
        qa_dir = self.root / "wide_qa"
        self.assertEqual(nle.main(["--edit-ir", str(ir_path), "--out-dir", str(nle_dir), "--validate"]), 0)
        xml_text = (nle_dir / "WideHero.fcpxml").read_text(encoding="utf-8")
        self.assertIn("<timeMap>", xml_text)
        self.assertIn('name="A1_dialogue"', xml_text)
        self.assertIn('name="A4_music"', xml_text)
        self.assertEqual(dqa.main(["--edit-ir", str(ir_path), "--out-dir", str(qa_dir), "--nle-dir", str(nle_dir)]), 0)

    def test_slate_excluded_dict_transition_and_mismatched_baseline(self):
        ir_path, _ = self._build_synthetic_project()
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        # Append a dark SLATE END_CARD and use dict transition_in + silent A2_sfx stem
        silent_wav = self.root / "stems" / "A2_sfx.wav"
        _run_ff("-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=6.0", "-c:a", "pcm_s24le", silent_wav)
        ir["clips"][1]["transition_in"] = {"type": "dissolve", "frames": 8}
        ir["clips"][2]["id"] = "END_CARD"
        ir["clips"][2]["scene_id"] = "SLATE"
        ir_path.write_text(json.dumps(ir, ensure_ascii=False, indent=2), encoding="utf-8")

        # Mismatched-duration baseline (2.0s vs 6.0s timeline)
        short_base = _make_bt709_clip(self.root / "short_base.mp4", width=180, height=320, seconds=2.0, broken_bt601=True)
        nle_dir = self.root / "nle_slate"
        qa_dir = self.root / "qa_slate"
        self.assertEqual(nle.main(["--edit-ir", str(ir_path), "--out-dir", str(nle_dir), "--validate"]), 0)
        self.assertIn("transition_in=dissolve(8f)", (nle_dir / "ProSpot_测试.fcpxml").read_text(encoding="utf-8"))
        self.assertEqual(
            dqa.main(["--edit-ir", str(ir_path), "--out-dir", str(qa_dir), "--baseline", str(short_base), "--nle-dir", str(nle_dir)]),
            0,
        )
        rep = json.loads((qa_dir / "qc_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["visual"]["color_summary"]["slate_shots_excluded"], 1)
        self.assertEqual(rep["visual"]["color_summary"]["content_shot_count"], 2)
        self.assertFalse(rep["baseline_comparison"]["duration_aligned"])
        self.assertEqual(rep["baseline_comparison"]["color_source"], "matched_raw_sources")


if __name__ == "__main__":
    unittest.main()
