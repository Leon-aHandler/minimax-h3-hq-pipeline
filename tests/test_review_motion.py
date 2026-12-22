"""CPU checks for H3 motion review and frame alignment."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qa_media import FFMPEG, FFPROBE, ff
from review_motion import _cues, review_motion


def rows(count, delta=2):
    return [dict(time_s=round(i / 24, 6), delta=delta if i else None, detail=6) for i in range(count)]


class CueTests(unittest.TestCase):
    def test_abrupt_change_requires_both_thresholds(self):
        data = rows(24)
        data[8]["delta"] = 68
        data[17]["delta"] = 15
        cue, = _cues("pass2", data)
        self.assertEqual((cue["kind"], cue["frame"], cue["time_s"]), ("abrupt_change", 8, 0.333333))
        self.assertEqual(_cues("pass2", rows(24, delta=25)), [])

    def test_sustained_intervals_include_final_frame(self):
        data = rows(30)
        for r in data[1:13]:
            r["delta"] = 0.05
        for r in data[-7:]:
            r["detail"] = 2
        cues = _cues("pass1", data)
        self.assertCountEqual([(c["kind"], c["frame"], c["end_frame"]) for c in cues],
                              [("near_freeze", 0, 12), ("detail_drop", 23, 29)])

    def test_short_hold_and_brief_defocus(self):
        data = rows(11, delta=0)
        for r in data[3:8]:
            r["detail"] = 1
        self.assertEqual(_cues("pass2", data), [])


@unittest.skipUnless(FFMPEG.is_file() and FFPROBE.is_file(), "requires FFmpeg and FFprobe")
class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.clip("p2", 24, 22)

    def clip(self, name, rate, frames):
        path = self.root / f"{name}.mp4"
        ff("-f", "lavfi", "-i", f"color=gray:s=96x64:r={rate}", "-frames:v", frames,
           "-c:v", "libx264", "-threads", 1, path)
        return path

    def test_two_pass_sheet_and_json(self):
        report = review_motion(self.source, self.root, 22, self.clip("p1", 24, 22))
        self.assertEqual(report, json.loads((self.root / "motion.json").read_text(encoding="utf-8")))
        self.assertTrue(Path(report["contact_sheet"]).is_file())
        self.assertEqual([c["track"] for c in report["cues"]], ["pass1", "pass2"])
        self.assertEqual(len(report["tracks"]["pass1"]["per_frame"]), 22)
        self.assertEqual(report["sampled_frames"], sorted(set(report["sampled_frames"])))

    def test_refuse_missing_extra_and_mistimed_frames(self):
        for n in (21, 23):
            with self.assertRaisesRegex(ValueError, "decoded frames"):
                review_motion(self.source, self.root, n)
        with self.assertRaisesRegex(ValueError, "24 fps"):
            review_motion(self.source, self.root, 22, self.clip("p1", 25, 22))
        self.assertFalse((self.root / "motion.json").exists())


if __name__ == "__main__":
    unittest.main()
