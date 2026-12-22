"""CPU-only variable-duration checks for inspect and compare."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qa_media as qa


class VariableFrameTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = (self.root / "first.mp4", self.root / "second.mp4")

    def test_contact_marks_preserve_baseline_and_span_other_lengths(self):
        def extract(path, marks, canvas):
            return dict.fromkeys(marks, Image.new("RGB", canvas))

        with patch.object(qa, "clip_evidence", return_value={}) as inspect, patch.object(qa, "frames_from", side_effect=extract) as frames:
            qa.inspect_pair(self.paths, self.root)
            self.assertEqual(frames.call_args.args[1], [0, 12, 19, 29, 42, 54, 66, 78, 90, 102, 112, 123])
            for count in (1, 5, 73, 141):
                qa.inspect_pair(self.paths, self.root, expected_frames=count)
                self.assertEqual(inspect.call_args.kwargs["expected_frames"], count)
                marks = frames.call_args.args[1]
                self.assertEqual((marks[0], marks[-1]), (0, count - 1))
                self.assertEqual(marks, sorted(set(marks)))
                self.assertEqual(len(marks), min(12, count))

    def test_invalid_or_mismatched_frame_counts(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            qa.inspect_pair(self.paths, self.root, expected_frames=0)
        with self.assertRaisesRegex(ValueError, "same positive"):
            qa.comparison_video(self.paths, [{"frames": 56}, {"frames": 73}], self.root, self.root)

    def test_invalid_crop_stops_before_extraction(self):
        record = {"frames": 73, "ffprobe": {"streams": [{"codec_type": "video", "width": 96, "height": 64}]}}
        roi = self.root / "roi.json"
        for frame, width, message in ((-1, 96, "0..72"), (73, 96, "0..72"), (72, 97, "96x64")):
            roi.write_text(json.dumps([{"label": "test", "frame": frame, "left": [0, 0, width, 64]}]))
            with self.assertRaisesRegex(ValueError, f"{message}.*--regions"):
                qa.crop_sheet(self.paths, [record, record], roi, self.root)

    @unittest.skipUnless(qa.FFMPEG.is_file() and qa.FFPROBE.is_file(), "FFmpeg and FFprobe required")
    def test_cli_inspect_compare_and_recheck_short_pair(self):
        for i, path in enumerate(self.paths):
            qa.ff(
                "-f", "lavfi", "-i", f"color=c=navy:s={320 + i * 160}x{180 + i * 90}:r=24",
                "-f", "lavfi", "-i", f"sine=frequency={300 + i * 100}:sample_rate=32000",
                "-t", "0.916667", "-c:v", "libx264", "-threads:v", 2, "-ac", 2, "-c:a", "aac", path,
            )
        roi = self.root / "roi.json"
        roi.write_text(json.dumps([{"label": "last", "frame": 21, "left": [0, 0, 64, 64]}]))
        cmd = [
            sys.executable, "-X", "utf8", qa.__file__, "--pass1", self.paths[0], "--pass2", self.paths[1],
            "--evidence-dir", self.root, "--export-dir", self.root, "--regions", roi,
        ]
        qa.run(*cmd, "inspect", "--frames", 22)
        for _ in range(2):
            qa.run(*cmd, "compare")
            data = json.loads((self.root / "comparison-verification.json").read_text(encoding="utf-8"))
            self.assertEqual(data["comparison"]["frames"], 22)
            self.assertEqual([s["frames_checked"] for s in data["comparison"]["panel_source_ssim"]], [22, 22])
            self.assertTrue((self.root / qa.CROPS).is_file())


if __name__ == "__main__":
    unittest.main()
