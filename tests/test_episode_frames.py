"""Integration checks for in-points in an FFmpeg raw RGB pipe."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from config_loader import load_config, resolve_binary
from episode_frames import decode_rgb


class TestEpisodeFrames(unittest.TestCase):
    def test_inpoint_and_last_frame(self):
        ff = [str(resolve_binary(load_config()["ffmpeg"], "ffmpeg")), "-v", "error", "-nostdin",
              "-xerror", "-threads", "1", "-filter_threads", "1"]
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "片段.mkv"
            frames = [bytes([i, 40, 240 - i]) * (32 * 48) for i in range(124)]
            subprocess.run([*ff, "-f", "rawvideo", "-s", "32x48", "-pix_fmt", "rgb24",
                            "-framerate", "24", "-i", "pipe:0", "-c:v", "ffv1", "-threads",
                            "1", str(source)], input=b"".join(frames), check=True)
            for lo, hi in ((0, 4), (30, 124), (39, 123), (123, 124)):
                with self.subTest(start=lo, stop=hi):
                    result = list(decode_rgb(ff, source, lo, hi, (32, 48)))
                    self.assertEqual(result, list(enumerate(frames[lo:hi], lo)))
            with self.assertRaisesRegex(RuntimeError, "short RGB frame 124"):
                list(decode_rgb(ff, source, 123, 125, (32, 48)))
            with self.assertRaises(ValueError):
                list(decode_rgb(ff, source, 12, 12, (32, 48)))


if __name__ == "__main__":
    unittest.main()
