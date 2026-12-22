"""Real FFmpeg round trips on small synthetic plates, no network or GPU."""
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import composite_layers as comp
import mask_track

SIZE = (128, 80)


class Layers(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / "plate.mp4"
        self.spec = self.root / "layers.json"
        self.out = self.root / "render.mp4"
        self.video = comp.Video(SIZE, 12, Fraction(24), "iec61966-2-1", "tv", True)

    def write(self, layers):
        self.spec.write_text(json.dumps({"layers": layers}), encoding="utf-8")

    def test_scripts_can_start_with_isolated_interpreter(self):
        for name in ("mask_track.py", "composite_layers.py"):
            entry = ROOT / "scripts" / name
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", entry, "--help"],
                                    cwd=self.root, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
            self.assertIn(b"--input", result.stdout)

    def make_video(self, audio=True, trc="iec61966-2-1", value_range="tv", rate="24"):
        if not comp.qa.FFMPEG.is_file() or not comp.qa.FFPROBE.is_file():
            self.skipTest("Configured ffmpeg/ffprobe unavailable")
        sound = ["-f", "lavfi", "-i", "sine=frequency=400:sample_rate=32000:duration=0.5"] if audio else []
        comp.qa.run(comp.qa.FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                    f"color=color=gray:size=128x80:rate={rate}:duration=0.5", *sound,
                    "-pix_fmt", "yuv420p", "-vf",
                    f"setparams=range={value_range}:color_primaries=bt709:color_trc={trc}:colorspace=bt709",
                    "-c:v", "libx264", "-threads", 2, "-c:a", "aac", "-ac", 2, self.base)

    def test_alpha_linear_light_offsets_feather_and_holdout(self):
        Image.new("RGBA", SIZE, (255, 0, 0, 128)).save(self.root / "red.png")
        mask = Image.new("L", SIZE)
        mask.paste(255, (0, 0, 32, 80))
        mask.save(self.root / "mask.png")
        original = np.zeros((80, 128, 3), dtype=np.float32)
        with ExitStack() as stack:
            fx = comp.make_layer(stack, dict(source="red.png", mask="mask.png", start_frame=2,
                                 end_frame=6, keyframes=[dict(frame=4, opacity=0, offset=[24, 0])]),
                                 self.root, self.video)
            for i in (0, 1, 4, 5, 6):
                frame = original.copy()
                fx(i, frame, original)
                self.assertFalse(frame.any())
            frame = original.copy()
            fx(3, frame, original)
            self.assertAlmostEqual(float(frame[10, 13, 0]), 64 / 255, places=5)
            self.assertFalse(frame[:, :12].any())
            self.assertFalse(frame[:, 44:].any())
            comp.make_layer(stack, dict(type="glow", mask="mask.png", feather_px=5,
                                        color="#0000ff"), self.root, self.video)(0, frame, original)
            self.assertGreater(frame[1, 33, 2], 0)
            comp.make_layer(stack, dict(type="holdout", mask="mask.png"),
                            self.root, self.video)(1, frame, original)
            self.assertFalse(frame[:, :32].any())
            self.assertTrue(frame[:, 32:].any())

    def test_patterns_numbering_alpha_and_validation(self):
        masks = self.root / "masks"
        masks.mkdir()
        for i in (1, 2):
            Image.new("RGBA", SIZE, (255, 255, 255, i)).save(masks / f"mask_{i:04d}.png")
        with ExitStack() as stack:
            for pat, start in [("masks", 0), ("masks/mask_%04d.png", 1), ("masks/mask_####.png", 1)]:
                read = comp.media(stack, self.root / pat, self.video, start, 2)
                self.assertEqual([int(comp.mask_plane(read(), "alpha")[0, 0]) for _ in range(2)], [1, 2])
            with self.assertRaisesRegex(ValueError, "Missing sequence"):
                comp.media(stack, masks, self.video, 0, 3)
            for bad in (dict(opacity=1.5), dict(feather_px=-1), dict(start_frame=13),
                        dict(keyframes=[dict(frame=1), dict(frame=0)]), dict(wrong_key=1)):
                with self.assertRaises(ValueError):
                    comp.make_layer(stack, dict(mask="masks", **bad), self.root, self.video)

    def test_video_overlay_audio_and_failure_atomicity(self):
        self.make_video()
        self.assertEqual(comp.inspect_video(self.base), self.video)
        # An RGBA animated plate, explicitly synchronized to the base.
        comp.qa.run(comp.qa.FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                    "color=red@0.5:size=128x80:rate=24:duration=0.5,format=rgba",
                    "-c:v", "qtrle", "-pix_fmt", "argb", self.root / "mist.mov")
        folder = self.root / "frames"
        folder.mkdir()
        for i in range(12):
            Image.new("L", SIZE, 255 if i == 4 else 0).save(folder / f"{i:06d}.png")
        self.write([dict(type="shadow", mask="frames/%06d.png", start_frame=4, end_frame=7,
                         mask_offset=4, opacity=.75),
                    dict(type="mist", source="mist.mov", start_frame=6, end_frame=9),
                    dict(type="match", gain=[1.6, 1, .75], lift=[.01, 0, 0], start_frame=10)])
        report = comp.composite(self.base, self.spec, self.out)
        self.assertTrue(report["technical_ok"])
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["source_audio"]["pcm_s16le_sha256"], report["output_audio"]["pcm_s16le_sha256"])
        self.assertEqual(comp.inspect_video(self.out), self.video)
        with comp.decode(self.out, self.video) as read:
            means = np.array([read()[:, :, :3].mean(axis=(0, 1)) for _ in range(12)])
        self.assertGreater(means[3, 0] - means[4, 0], 40)
        self.assertGreater(means[7, 0] - means[7, 2], 45)
        self.assertLess(abs(means[7, 2] - means[0, 2]), 7)
        self.assertLess(np.abs(means[9] - means[0]).max(), 5)
        self.assertGreater(means[11, 0] - means[11, 2], 34)
        with self.assertRaises(FileExistsError):
            comp.composite(self.base, self.spec, self.out)
        with self.assertRaises(FileExistsError):
            comp.composite(self.base, self.spec, self.base)
        with self.assertRaises(FileExistsError):
            comp.composite(self.base, self.spec, self.root / "other.mp4", self.spec)
        bad = self.root / "unpublished.mp4"
        with patch.object(comp.qa, "verify", side_effect=ValueError("bad audio")):
            with self.assertRaisesRegex(ValueError, "bad audio"):
                comp.composite(self.base, self.spec, bad)
        self.assertFalse(bad.exists())
        self.assertFalse(bad.with_suffix(".layers.json").exists())

    def test_match_linear_clip_opacity_and_validation(self):
        original = np.full((2, 2, 3), .75, dtype=np.float32)
        canvas = original.copy()
        with ExitStack() as stack:
            fx = comp.make_layer(stack, dict(type="match", gain=[1.6, 1, .5], lift=[0, -.05, .1],
                                 opacity=.5, keyframes=[dict(frame=4, opacity=1.0)]), self.root, self.video)
            fx(0, canvas, original)
            np.testing.assert_allclose(canvas[0, 0], [.875, .725, .6125], atol=1e-6)
            fx(4, canvas, original)
            np.testing.assert_allclose(canvas[0, 0], [1, .675, .40625], atol=1e-6)
            for bad in (dict(gain=[]), dict(lift=[0, 0, .5]), dict(gain=[0, 1, 1]),
                        dict(gain=[1, 2.5, 1]), dict(lift=[0, 0, float("nan")]), dict(mask="junk"),
                        dict(keyframes=[dict(frame=4, offset=[1, 2])])):
                with self.assertRaises(ValueError):
                    comp.make_layer(stack, dict(type="match", **bad), self.root, self.video)

    def test_silent_noninteger_fps_full_range(self):
        self.make_video(False, "bt709", "pc", "24000/1001")
        Image.new("L", SIZE, 150).save(self.root / "matte.png")
        self.write([dict(type="glow", mask="matte.png")])
        data = comp.composite(self.base, self.spec, self.out)
        self.assertEqual(data["fps"], "24000/1001")
        self.assertEqual(data["color"]["range"], "pc")
        self.assertFalse(data["audio_present"])

    def test_failure_missing_or_wrong_dimensions(self):
        self.make_video()
        Image.new("L", (4, 8)).save(self.root / "tiny.png")
        self.write([dict(type="overlay", mask="tiny.png")])
        with self.assertRaisesRegex(ValueError, "Expected one"):
            comp.composite(self.base, self.spec, self.out)
        self.assertFalse(self.out.exists())
        self.write([dict(type="glow", mask="m%06d.png")])
        with self.assertRaisesRegex(ValueError, "Missing sequence"):
            comp.composite(self.base, self.spec, self.out)
        self.assertFalse(self.out.exists())

    def test_bad_rate_and_short_overlay_are_rejected(self):
        self.make_video()
        for rate, duration, message in ((30, "0.5", "size/fps"), (24, "0.25", "Too few")):
            path = self.root / f"overlay-{rate}.mp4"
            comp.qa.run(comp.qa.FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                        f"color=red:size=128x80:rate={rate}:duration={duration}",
                        "-c:v", "libx264", "-threads", 2, "-pix_fmt", "yuv420p", path)
            self.write([dict(type="overlay", source=path.name)])
            with self.assertRaisesRegex(ValueError, message):
                comp.composite(self.base, self.spec, self.out)
            self.assertFalse(self.out.exists())

    def test_tracking_bidirectional_and_correction(self):
        try:
            mask_track.opencv()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        if not comp.qa.FFMPEG.is_file() or not comp.qa.FFPROBE.is_file():
            self.skipTest("Configured ffmpeg/ffprobe unavailable")
        # Translate a textured subject 2 px/frame to check remap direction.
        subject = np.random.default_rng(0).integers(75, 240, (28, 28), dtype=np.uint8)
        for i in range(12):
            frame = np.zeros((80, 128), dtype=np.uint8)
            x = 24 + 2*i
            frame[24:52, x:x+28] = subject
            Image.fromarray(frame).save(self.root / f"plate_{i:03d}.png")
        comp.qa.run(comp.qa.FFMPEG, "-v", "error", "-framerate", 24, "-i", self.root / "plate_%03d.png",
                    "-c:v", "libx264", "-threads", 2, "-pix_fmt", "yuv420p", self.base)
        correction = Image.new("L", SIZE)
        correction.paste(180, (48, 24, 62, 42))
        correction.save(self.root / "corrected.png")
        self.spec.write_text(json.dumps({"anchors": [
            dict(frame=3, polygon=[[30,24], [57,24], [57,51], [30,51]]),
            dict(frame=9, mask="corrected.png")]}), encoding="utf-8")
        target = self.root / "masks"
        result = mask_track.track(self.base, self.spec, target)
        self.assertEqual(result["anchor_frames"], [3, 9])
        self.assertEqual(len(list(target.glob("*.png"))), 12)
        self.assertTrue((target / result["preview"]).is_file())
        for i in (0, 3, 7):
            with Image.open(target / f"{i:06d}.png") as image:
                center = np.where(np.asarray(image) > 127)[1].mean()
                self.assertAlmostEqual(center, 37.5 + 2*i, delta=2)
        with Image.open(target / "000009.png") as image:
            np.testing.assert_array_equal(np.asarray(image), np.asarray(correction))
        with self.assertRaises(FileExistsError):
            mask_track.track(self.base, self.spec, target)
        self.spec.write_text('{"anchors":[{"frame":12,"mask":"corrected.png"}]}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            mask_track.track(self.base, self.spec, self.root / "fail")
        self.assertFalse((self.root / "fail").exists())

    def test_inpaint_small_moving_artifact_preserves_aac(self):
        try:
            mask_track.opencv()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        self.make_video()
        folder = self.root / "masks"
        folder.mkdir()
        for i in range(12):
            matte = Image.new("L", SIZE)
            if 1 <= i <= 10:
                matte.paste(255, (36+i, 30, 42+i, 38))
            matte.save(folder / f"{i:06d}.png")
        self.write([dict(type="overlay", mask="masks", color="#ff0000"),
                    dict(type="inpaint", mask="masks", radius_px=3, feather_px=1)])
        data = comp.composite(self.base, self.spec, self.out)
        repair, = data["repairs"]
        self.assertTrue(all(data["checks"].values()))
        self.assertEqual(repair["frames_repaired"], 10)
        self.assertLess(repair["peak_area_ratio"], .01)
        self.assertEqual(repair["review_frames"], [])
        self.assertIsNotNone(repair["samples"][-1]["flow_residual"])
        with comp.decode(self.out, self.video) as read:
            for i in range(12):
                rgb = read()[:, :, :3].astype(float)
                self.assertLess(np.abs(rgb[30:38, 36+i:42+i] - rgb[10, 10]).max(), 6)

    def test_inpaint_limits_and_precise_roi(self):
        try:
            mask_track.opencv()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        image = self.root / "matte.png"
        layer = dict(type="inpaint", mask="matte.png")
        with ExitStack() as stack:
            for bounds, reason in [((0, 35, 10, 40), "edge"), ((16, 10, 64, 50), "too large")]:
                matte = Image.new("L", SIZE)
                matte.paste(255, bounds)
                matte.save(image)
                fx = comp.make_layer(stack, layer, self.root, self.video)
                with self.assertRaisesRegex(ValueError, reason):
                    fx(0, None, None)
            for bad in [dict(radius_px=0), dict(max_area_ratio=.06), dict(temporal=.9),
                        dict(invert_mask=True), dict(offset=[3, 0])]:
                with self.assertRaises(ValueError):
                    comp.make_layer(stack, {**layer, **bad}, self.root, self.video)
            matte = Image.new("L", SIZE)
            matte.paste(255, (39, 22, 50, 31))
            matte.save(image)
            original = np.random.default_rng(9).random((80, 128, 3), dtype=np.float32)
            canvas = original.copy()
            fx = comp.make_layer(stack, {**layer, "feather_px": 0}, self.root, self.video)
            fx(0, canvas, original)
            outside = np.asarray(matte) == 0
            np.testing.assert_array_equal(canvas[outside], original[outside])
            self.assertTrue(np.any(canvas[~outside] != original[~outside]))
