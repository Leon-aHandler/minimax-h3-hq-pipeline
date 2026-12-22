"""Unit and FFmpeg 9.0.2 integration tests for flow_color_engine and film_display_prep upgrades."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import av
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from config_loader import load_config, resolve_binary
import film_display_prep as fdp
import flow_color_engine as fce


CFG = load_config()
FFMPEG = resolve_binary(CFG["ffmpeg"], "ffmpeg")
FFPROBE = resolve_binary(CFG["ffprobe"], "ffprobe")
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _make_synthetic_clip(
    out_path: Path,
    *,
    width: int = 160,
    height: int = 288,
    frames: int = 8,
    fps: int = 24,
    rgb_base: tuple[float, float, float] = (0.45, 0.42, 0.38),
    shadow_floor: float = 0.08,
    highlight_peak: float = 0.85,
    color_space: str = "smpte170m",
    color_transfer: str = "iec61966-2-1",
    color_primaries: str = "bt709",
    color_range: str = "tv",
) -> Path:
    """Create a deterministic SDR MP4 with controlled shadow/midtone/highlight ramp and color tags."""
    # Construct a vertical gradient frame with dark band (bottom 15%), midtone field (70%), bright band (top 15%)
    arr = np.zeros((height, width, 3), dtype=np.float32)
    h_hi = max(1, int(height * 0.15))
    h_lo = max(1, int(height * 0.15))
    r, g, b = rgb_base
    luma_base = max(1e-3, 0.2126 * r + 0.7152 * g + 0.0722 * b)
    chroma = np.array([r / luma_base, g / luma_base, b / luma_base], dtype=np.float32)

    # Highlight band
    arr[:h_hi, :, :] = np.clip(highlight_peak * chroma, 0.0, 1.0)
    # Midtone body with gentle horizontal shading
    grad = np.linspace(0.88, 1.12, width, dtype=np.float32)[None, :, None]
    arr[h_hi : height - h_lo, :, :] = np.clip(np.array([r, g, b], dtype=np.float32)[None, None, :] * grad, 0.0, 1.0)
    # Shadow band (simulates Flow milky floor when shadow_floor > 0.09)
    arr[height - h_lo :, :, :] = np.clip(shadow_floor * chroma, 0.0, 1.0)

    raw_bytes = np.rint(arr * 255.0).clip(0, 255).astype(np.uint8).tobytes() * frames
    cmd = [
        str(FFMPEG), "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0",
        "-vf", (
            f"scale=out_color_matrix={color_space}:out_range={color_range},format=yuv420p,"
            f"setparams=colorspace={color_space}:color_primaries={color_primaries}:"
            f"color_trc={color_transfer}:range={color_range}"
        ),
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
        "-colorspace", color_space, "-color_trc", color_transfer,
        "-color_primaries", color_primaries, "-color_range", color_range,
        str(out_path),
    ]
    res = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=False, creationflags=FLAGS)
    if res.returncode != 0:
        raise RuntimeError(f"Synthetic clip generation failed: {res.stderr.decode('utf-8', 'replace')}")
    return out_path


class FilmDisplayPrepUpgradeTests(unittest.TestCase):
    def test_commercial_presets_and_cube_luts_valid(self):
        luts = fdp.ensure_luts()
        expected = {
            "kodak2383_restrained",
            "kodak2383_storm_drama",
            "arri_natural_deadpan",
            "commercial_clean_luxury",
            "commercial_warm_lifestyle",
        }
        self.assertTrue(expected.issubset(set(fdp.PRESETS.keys())))
        for name in ("commercial_clean_luxury", "commercial_warm_lifestyle"):
            lut_path = luts[name]
            self.assertTrue(lut_path.is_file(), f"Missing LUT file: {lut_path}")
            lines = lut_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], f'TITLE "{name}"')
            self.assertEqual(lines[1], "LUT_3D_SIZE 33")
            data_lines = [ln for ln in lines[4:] if ln.strip()]
            self.assertEqual(len(data_lines), 33 ** 3)
            # First entry is (0,0,0) black; last entry is (1,1,1) white
            black = [float(x) for x in data_lines[0].split()]
            white = [float(x) for x in data_lines[-1].split()]
            self.assertTrue(all(0.0 <= v <= 1.0 for v in black + white))
            if name == "commercial_clean_luxury":
                # Neutral crisp blacks, clean commercial whites with gentle highlight shoulder
                self.assertLess(max(black), 0.008)
                self.assertGreaterEqual(min(white), 0.935)
                self.assertLessEqual(max(white), 0.978)
            else:
                # Warm golden highlight kiss (R > B at highlights), clean shadow grounding
                self.assertLess(max(black), 0.012)
                self.assertGreater(white[0], white[2])
                self.assertGreaterEqual(min(white), 0.900)

    def test_resolution_normalized_scaling(self):
        base = fdp.PRESETS["kodak2383_restrained"]
        # Exact 1.0x identity at 1440x832
        s1440 = fdp.scale_preset_for_dims(base, 1440, 832)
        self.assertEqual(s1440.promist_sigma, base.promist_sigma)
        self.assertEqual(s1440.halation_sigma, base.halation_sigma)
        self.assertEqual(s1440.edge_blur_sigma, base.edge_blur_sigma)
        self.assertEqual(s1440.edge_ca_px, base.edge_ca_px)

        # Scaled down at 720x1280, scaled up at 1920x1080, clamped at 4K / ultra-wide
        s720v = fdp.scale_preset_for_dims(base, 720, 1280)
        self.assertAlmostEqual(s720v.promist_sigma, base.promist_sigma * (1280 / 1440.0), places=2)
        s1080 = fdp.scale_preset_for_dims(base, 1920, 1080)
        self.assertAlmostEqual(s1080.promist_sigma, base.promist_sigma * (1920 / 1440.0), places=2)
        s4k = fdp.scale_preset_for_dims(base, 3840, 2160)
        self.assertAlmostEqual(s4k.promist_sigma, base.promist_sigma * 2.5, places=2)
        self.assertEqual(s4k.edge_ca_px, 2)
        stiny = fdp.scale_preset_for_dims(base, 320, 240)
        self.assertAlmostEqual(stiny.promist_sigma, base.promist_sigma * 0.5, places=2)

    def test_build_optical_filtergraph_for_dims_gbrp12le_and_ffmpeg_exec(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = _make_synthetic_clip(td / "in.mp4", width=160, height=288, frames=6)
            fg, extra = fdp.build_optical_filtergraph_for_dims(
                160, 288, "commercial_clean_luxury",
                clean_veo=True, in_label="0:v", mask_label="1:v", out_label="vout", mask_dir=td,
            )
            self.assertIn("format=gbrp12le", fg)
            self.assertNotIn("gbrp16le", fg)
            self.assertNotIn("unsharp", fg)
            self.assertIn("bilateral=", fg)
            self.assertEqual(len(extra), 2)
            self.assertEqual(extra[0], "-i")
            self.assertNotIn("-loop", extra)
            self.assertTrue(Path(extra[1]).is_file())

            # Execute in FFmpeg 9.0.2 WITHOUT -shortest to verify maskedmerge terminates cleanly
            out = td / "out.mp4"
            res = subprocess.run(
                [
                    str(FFMPEG), "-hide_banner", "-v", "error", "-y",
                    "-i", str(src), *extra,
                    "-filter_complex", fg, "-map", "[vout]",
                    "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p",
                    *fce.BT709_ENCODE_ARGS, str(out),
                ],
                capture_output=True, check=False, timeout=20, creationflags=FLAGS,
            )
            self.assertEqual(res.returncode, 0, res.stderr.decode("utf-8", "replace"))
            probed = fce.probe_video_stream(out, FFPROBE)
            self.assertEqual(int(probed["nb_frames"]), 6)
            self.assertEqual(probed["color_space"], "bt709")
            self.assertEqual(probed["color_transfer"], "bt709")
            self.assertEqual(probed["color_primaries"], "bt709")
            self.assertEqual(probed["color_range"], "tv")

            # Overrides: disable grain & halation & mask
            fg2, extra2 = fdp.build_optical_filtergraph_for_dims(
                160, 288, "commercial_warm_lifestyle",
                grain_strength=0.0, halation_strength=0.0, mask_label=None,
            )
            self.assertEqual(extra2, [])
            self.assertNotIn("noise=", fg2)
            self.assertNotIn("blend=all_mode=addition", fg2)

    def test_all_five_presets_preserve_chroma_in_maskedmerge(self):
        """Regression guard: Stage 4 maskedmerge must NEVER negotiate to gray when edge_ca_px == 0."""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src = td / "vivid_orange.mp4"
            subprocess.run(
                [
                    str(FFMPEG), "-hide_banner", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=0xE06020:s=160x160:r=24:d=0.15",
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                    *fce.BT709_ENCODE_ARGS, str(src),
                ],
                check=True, capture_output=True, creationflags=FLAGS,
            )
            for preset_name in fdp.PRESETS:
                fg, extra = fdp.build_optical_filtergraph_for_dims(
                    160, 160, preset_name,
                    in_label="0:v", mask_label="1:v", out_label="vout", mask_dir=td,
                )
                self.assertNotIn("format=gray", fg)
                out = td / f"chroma_{preset_name}.mp4"
                res = subprocess.run(
                    [
                        str(FFMPEG), "-hide_banner", "-v", "error", "-y",
                        "-i", str(src), *extra,
                        "-filter_complex", fg, "-map", "[vout]",
                        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                        *fce.BT709_ENCODE_ARGS, str(out),
                    ],
                    capture_output=True, check=False, timeout=20, creationflags=FLAGS,
                )
                self.assertEqual(res.returncode, 0, f"{preset_name}: {res.stderr.decode('utf-8', 'replace')}")
                with av.open(str(out)) as container:
                    arr = next(container.decode(video=0)).to_ndarray(format="rgb24").astype(np.float32)
                mean_r, mean_g, mean_b = [float(arr[:, :, ch].mean()) for ch in range(3)]
                # Vivid orange (224, 96, 32) must stay strongly warm/chromatic (R >> G >> B), never monochrome!
                self.assertGreater(mean_r - mean_b, 120.0, f"{preset_name} lost chroma: RGB={[mean_r, mean_g, mean_b]}")
                self.assertGreater(mean_r - mean_g, 60.0, f"{preset_name} shifted hue: RGB={[mean_r, mean_g, mean_b]}")


class FlowColorEngineTests(unittest.TestCase):
    def test_bt709_conform_fixes_google_flow_hybrid_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            raw = _make_synthetic_clip(
                td / "flow_hybrid.mp4",
                color_space="smpte170m",
                color_transfer="iec61966-2-1",
                color_primaries="bt709",
                color_range="tv",
            )
            before = fce.probe_video_stream(raw, FFPROBE)
            self.assertEqual(before["color_space"], "smpte170m")
            self.assertEqual(before["color_transfer"], "iec61966-2-1")

            vf = fce.build_bt709_conform_filter(before)
            self.assertIn("min=170m", vf)
            self.assertIn("tin=iec61966-2-1", vf)
            self.assertIn("m=709:t=709:p=709:r=limited", vf)
            self.assertIn("setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv", vf)

            # None / full-dict / PC-range edge cases
            self.assertIn("m=709:t=709:p=709:r=limited", fce.build_bt709_conform_filter(None))
            self.assertIn("rin=full", fce.build_bt709_conform_filter({"pix_fmt": "yuvj420p"}))
            self.assertIn("min=170m", fce.build_bt709_conform_filter({"streams": [before]}))

            out = td / "conformed.mp4"
            report = fce.conform_video_bt709(raw, out, optical_preset="commercial_warm_lifestyle", clean_veo=True)
            self.assertEqual(report["color_after"], {
                "color_range": "tv",
                "color_space": "bt709",
                "color_transfer": "bt709",
                "color_primaries": "bt709",
            })

    def test_sequence_color_matching_cdl_bounds_xml_and_ffmpeg_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Scene SC01: 3 clips with strong exposure, milky black-floor, and WB drift
            c_dark = _make_synthetic_clip(
                td / "s01_dark_cool.mp4", rgb_base=(0.24, 0.27, 0.34), shadow_floor=0.06, highlight_peak=0.72
            )
            c_hero = _make_synthetic_clip(
                td / "s02_mid_neutral.mp4", rgb_base=(0.44, 0.41, 0.36), shadow_floor=0.11, highlight_peak=0.84
            )
            c_milky = _make_synthetic_clip(
                td / "s03_bright_warm_milky.mp4", rgb_base=(0.64, 0.56, 0.42), shadow_floor=0.17, highlight_peak=0.90
            )
            # Scene SC02: separate scene
            c_sc2 = _make_synthetic_clip(
                td / "s04_scene2.mp4", rgb_base=(0.35, 0.38, 0.44), shadow_floor=0.04, highlight_peak=0.80
            )

            specs = [
                {"id": "S01", "path": str(c_dark), "scene_id": "SC01"},
                {"id": "S02", "path": str(c_hero), "scene_id": "SC01"},
                {"id": "S03", "path": str(c_milky), "scene_id": "SC01"},
                {"id": "S04", "path": str(c_sc2), "scene_id": "SC02"},
            ]
            rep = fce.analyze_sequence_color(specs, hero_policy="median", target_black_p05=0.045)
            self.assertEqual(rep["schema_version"], "flow_color_analysis.v1")
            self.assertEqual(len(rep["clips"]), 4)
            sc1 = rep["scenes"]["SC01"]
            self.assertEqual(sc1["hero_id"], "S02")

            # Variance must tighten significantly across SC01
            self.assertLess(sc1["variance_after"]["medY_span"], sc1["variance_before"]["medY_span"] * 0.70)
            self.assertLess(sc1["variance_after"]["rb_span"], sc1["variance_before"]["rb_span"] * 0.60)
            # Milky clip S03 black floor pulled down without crushing < 0.015
            s03 = rep["by_id"]["S03"]
            self.assertLess(s03["stats_after"]["p05"], s03["stats_before"]["p05"])
            self.assertGreaterEqual(s03["stats_after"]["p05"], 0.015)

            # Verify strict CDL parameter bounds on every clip
            for c in rep["clips"]:
                cdl = c["cdl"]
                for s in cdl["slope"]:
                    self.assertTrue(fce.SLOPE_MIN <= s <= fce.SLOPE_MAX, f"slope out of bounds: {s}")
                for o in cdl["offset"]:
                    self.assertTrue(fce.OFFSET_MIN <= o <= fce.OFFSET_MAX, f"offset out of bounds: {o}")
                for p in cdl["power"]:
                    self.assertTrue(fce.POWER_MIN <= p <= fce.POWER_MAX, f"power out of bounds: {p}")
                self.assertTrue(fce.SAT_MIN <= cdl["saturation"] <= fce.SAT_MAX)

            # Verify ASC CDL v1.01 XML output
            cdl_xml = fce.write_asc_cdl(rep, td / "sequence.cdl")
            self.assertTrue(cdl_xml.is_file())
            tree = ET.parse(cdl_xml)
            root = tree.getroot()
            ns = {"cdl": "urn:ASC:CDL:v1.01"}
            self.assertEqual(root.tag, "{urn:ASC:CDL:v1.01}ColorDecisionList")
            decisions = root.findall("cdl:ColorDecision", ns)
            self.assertEqual(len(decisions), 4)
            ids = [d.find("cdl:ColorCorrection", ns).attrib["id"] for d in decisions]
            self.assertEqual(ids, ["S01", "S02", "S03", "S04"])
            for d in decisions:
                cc = d.find("cdl:ColorCorrection", ns)
                sop = cc.find("cdl:SOPNode", ns)
                sat = cc.find("cdl:SatNode/cdl:Saturation", ns)
                self.assertEqual(len(sop.find("cdl:Slope", ns).text.split()), 3)
                self.assertEqual(len(sop.find("cdl:Offset", ns).text.split()), 3)
                self.assertEqual(len(sop.find("cdl:Power", ns).text.split()), 3)
                self.assertTrue(0.5 <= float(sat.text) <= 1.5)

            # Verify FFmpeg 9.0.2 executes the generated CDL filter cleanly & matches predicted tonal direction
            s03_out = td / "s03_matched.mp4"
            fce.conform_video_bt709(c_milky, s03_out, cdl=s03["cdl"])
            probed_s03 = fce.probe_video_stream(s03_out, FFPROBE)
            self.assertEqual(probed_s03["color_space"], "bt709")
            self.assertEqual(probed_s03["color_transfer"], "bt709")
            with av.open(str(s03_out)) as container:
                f0 = next(container.decode(video=0))
                arr = f0.to_ndarray(format="rgb24").astype(np.float32) / 255.0
            luma_out = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            measured_p05 = float(np.percentile(luma_out, 5))
            measured_med = float(np.median(luma_out))
            # Allow modest BT.601->BT.709 + yuv420p quantization tolerance while verifying real reduction
            self.assertLess(measured_p05, s03["stats_before"]["p05"] - 0.02)
            self.assertAlmostEqual(measured_med, s03["stats_after"]["medY"], delta=0.05)

    def test_explicit_hero_and_first_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            c1 = _make_synthetic_clip(td / "a.mp4", rgb_base=(0.30, 0.30, 0.30), shadow_floor=0.05)
            c2 = _make_synthetic_clip(td / "b.mp4", rgb_base=(0.55, 0.50, 0.45), shadow_floor=0.06)
            rep = fce.analyze_sequence_color(
                [
                    {"id": "A", "src": str(c1), "scene_id": "S1", "is_hero": True},
                    {"id": "B", "src": str(c2), "scene_id": "S1"},
                ],
                hero_policy="median",
            )
            self.assertEqual(rep["scenes"]["S1"]["hero_id"], "A")
            # Explicit hero with clean shadows stays identity
            self.assertEqual(rep["by_id"]["A"]["cdl"]["offset"], [0.0, 0.0, 0.0])
            self.assertEqual(rep["by_id"]["A"]["cdl"]["power"], [1.0, 1.0, 1.0])

            rep_first = fce.analyze_sequence_color(
                [
                    {"id": "A", "src": str(c1), "scene_id": "S1"},
                    {"id": "B", "src": str(c2), "scene_id": "S1"},
                ],
                hero_policy="first",
            )
            self.assertEqual(rep_first["scenes"]["S1"]["hero_id"], "A")

    def test_cli_analyze_and_conform(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            c1 = _make_synthetic_clip(td / "clip1.mp4", rgb_base=(0.35, 0.35, 0.40), shadow_floor=0.12)
            c2 = _make_synthetic_clip(td / "clip2.mp4", rgb_base=(0.55, 0.48, 0.40), shadow_floor=0.14)
            manifest = td / "clips.json"
            manifest.write_text(
                json.dumps({"clips": [{"id": "C1", "path": "clip1.mp4"}, {"id": "C2", "path": "clip2.mp4"}]}),
                encoding="utf-8",
            )
            out_json = td / "color.json"
            out_cdl = td / "color.cdl"
            rc = fce.main([
                "analyze", "--clips", str(manifest),
                "--out-json", str(out_json), "--out-cdl", str(out_cdl),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_cdl.is_file())

            out_mp4 = td / "conformed_cli.mp4"
            rc2 = fce.main([
                "conform", "--input", str(c1), "--output", str(out_mp4),
                "--preset", "commercial_clean_luxury", "--clean-veo",
            ])
            self.assertEqual(rc2, 0)
            self.assertTrue(out_mp4.is_file())

    def test_real_flow_fixtures_readonly_if_present(self):
        takes_dir = REPO_ROOT / "runtime" / "duoxie-flow01" / "takes"
        ep03 = REPO_ROOT / "runtime" / "ep03-flow01" / "takes" / "A.mp4"
        duoxie_clips = [
            {"id": sid, "path": str(takes_dir / f"{sid}.mp4"), "scene_id": "SC01"}
            for sid in ("S01", "S03", "S04", "S08", "S09")
            if (takes_dir / f"{sid}.mp4").is_file()
        ]
        if len(duoxie_clips) >= 3:
            rep = fce.analyze_sequence_color(duoxie_clips, hero_policy="median", target_black_p05=0.045)
            sc = rep["scenes"]["SC01"]
            self.assertLess(sc["variance_after"]["medY_span"], sc["variance_before"]["medY_span"])
            self.assertLess(sc["variance_after"]["rb_span"], sc["variance_before"]["rb_span"])
            self.assertLess(sc["variance_after"]["p05_mean"], sc["variance_before"]["p05_mean"])
        if ep03.is_file():
            st = fce.probe_video_stream(ep03, FFPROBE)
            vf = fce.build_bt709_conform_filter(st)
            self.assertIn("m=709:t=709:p=709:r=limited", vf)


if __name__ == "__main__":
    unittest.main()
