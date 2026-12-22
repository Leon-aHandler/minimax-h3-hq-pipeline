"""CPU tests for depth packing and handoff to H3."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from composite_layers import decode, inspect_video
from pack_depth_control import numbered_frames, pack


class DepthClip(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)
        self.out = self.source / "out"
        for i in range(1, 6):
            im = Image.new("L", (64, 32), 3)
            im.paste(i * 40, (32, 0, 64, 32))
            im.save(self.source / f"{i:03d}.png")

    def run_pack(self, **kwargs):
        return pack(self.source, self.out, (64, 32), 5, start=1, **kwargs)

    def test_encode_and_decode(self):
        plate = self.source / "window.png"
        Image.new("L", (64, 32), 21).save(plate)
        record = self.run_pack(background=plate, cutoff=3)
        self.assertEqual(record["input_ranges"], [[21, i * 40] for i in range(1, 6)])
        path = self.out / "depth.mp4"
        video = inspect_video(path)
        self.assertEqual((video.frames, video.fps, video.size, video.audio), (5, 24, (64, 32), False))
        with decode(path, video, gray=True) as read:
            for i in range(1, 6):
                img = read()
                self.assertAlmostEqual(int(img[10, 8]), 21, delta=3)
                self.assertAlmostEqual(int(img[10, 50]), i * 40, delta=3)
        with self.assertRaises(FileExistsError):
            self.run_pack()

    def test_numbering(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            numbered_frames(self.source, 5)
        with self.assertRaisesRegex(ValueError, "17k"):
            numbered_frames(self.source, 6)
        Image.new("L", (64, 32)).save(self.source / "1.png")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.run_pack()

    def test_bad_inputs_do_not_publish(self):
        for bad in (Image.new("RGB", (64, 32)), Image.new("L", (32, 32)),
                    Image.new("I;16", (64, 32))):
            bad.save(self.source / "002.png")
            with self.assertRaisesRegex(ValueError, "grayscale"):
                self.run_pack()
            self.assertFalse(self.out.exists())

    def test_no_signal(self):
        for p in self.source.glob("*.png"):
            Image.new("L", (64, 32), 100).save(p)
        with self.assertRaisesRegex(ValueError, "spatial"):
            self.run_pack()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
