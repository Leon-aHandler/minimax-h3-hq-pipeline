"""Historical preview visibility, pairing and wall-clock accounting tests."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import review_previews as review


def events():
    return [
        {"event": name, "monotonic_s": elapsed, "data": {"node": node, "prompt_id": "fixture"}}
        for name, elapsed, node in (("executed", 12, "14"), ("executing", 20, "25"),
                                    ("execution_success", 72, None))
    ]


class AccountingTests(unittest.TestCase):
    def test_rejection_and_missing_data_denominators(self):
        rows = [dict(elapsed_s=100, tail_s=t, preview_keep=p, final_keep=f)
                for t, p, f in [(60, False, False), (50, False, True), (20, True, True),
                                (30, None, False), (None, False, None), (None, True, False)]]
        report = review.summarize(rows)
        self.assertEqual(report["all_timed_tail_s"], 160)
        self.assertEqual(report["tail_share_on_timed_runs"], .4)
        self.assertEqual(report["paired"], 4)
        self.assertEqual(report["paired_and_timed_coverage"], .5)
        self.assertEqual(report["preview_unknown"], 1)
        self.assertEqual(report["final_unknown"], 1)
        self.assertEqual(report["preview_rejected_tail_s"], 110)
        self.assertEqual(report["false_rejections"], 1)
        self.assertEqual(report["false_rejection_rate"], .5)
        self.assertEqual(report["false_share_of_rejects"], .5)
        self.assertEqual(report["confirmed_upper_s"], 60)
        self.assertEqual(report["confirmed_upper_share_on_paired_timed"], .2)
        self.assertEqual(report["confirmed_upper_share_of_batch"], .1)

    def test_blank_labels_are_not_known_rejections_or_zero_savings(self):
        report = review.summarize([dict(elapsed_s=100, tail_s=None)])
        self.assertEqual(report["paired_coverage"], 0)
        self.assertEqual(report["final_unknown_share"], 1)
        for key in ("false_rejection_rate", "all_timed_tail_s", "confirmed_upper_s", "preview_rejected_tail_s"):
            self.assertIsNone(report[key])

    def test_tail_requires_order_and_same_prompt(self):
        self.assertEqual(review.tail_seconds(events(), 100), 60)
        mixed = events()
        mixed[-1]["data"]["prompt_id"] = "another"
        reordered = events()
        reordered[1]["monotonic_s"] = 10
        for batch in (mixed, reordered, events()[1:], events() * 2):
            self.assertIsNone(review.tail_seconds(batch, 100))
        self.assertIsNone(review.tail_seconds(events(), 50))


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "batch"
        self.run = self.root / "run-HIDDEN-reject"
        self.run.mkdir()
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.history = {"status": {"completed": True}, "outputs": {}}
        for node, name in (("14", "pass1-SECRET.mp4"), ("28", "pass2-SECRET.mp4")):
            (self.raw / name).write_bytes(b"not an actual movie")
            item = dict(filename=name, subfolder="", metadata=dict(frame_count=90, fps=24, width=64, height=32))
            self.history["outputs"][node] = {"images": [item]}
        review.write_json(self.run / "history.json", self.history)
        review.write_json(self.run / "result.json", {"elapsed_s": 100, "out": "HIDDEN-final-keep.mp4"})
        (self.run / "events.jsonl").write_text("\n".join(json.dumps(item) for item in events()), encoding="utf-8")
        self.seen = []

        def extract(path, marks, size):
            self.seen.append(path.name)
            return {n: Image.new("RGB", size, "#555555") for n in marks}

        hook = patch.object(review, "frames_from", side_effect=extract)
        hook.start()
        self.addCleanup(hook.stop)

    def test_no_preview_leak_and_first_round_frozen(self):
        timing = review.prepare([self.run], self.out)
        self.assertEqual(self.seen, ["pass1-SECRET.mp4"])
        self.assertEqual(timing["all_timed_tail_s"], 60)
        self.assertFalse((self.out / "revealed").exists())
        first = self.out / "blind/ratings.csv"
        for path in first.parent.iterdir():
            for secret in (b"SECRET", b"HIDDEN", b"pass2", b"final_keep"):
                self.assertNotIn(secret, path.read_bytes())
        with first.open(encoding="utf-8-sig", newline="") as fp:
            self.assertEqual(list(csv.DictReader(fp)), [{"id": "P0001", "preview_keep": "", "reason": ""}])
        first.write_text("id,preview_keep,reason\nP0001,0,打断\n", encoding="utf-8")
        review.reveal(self.out)
        self.assertEqual(self.seen[-1], "pass2-SECRET.mp4")
        with self.assertRaises(FileExistsError):
            review.reveal(self.out)
        first.write_text("id,preview_keep,reason\nP0001,1,changed\n", encoding="utf-8")
        final = self.out / "revealed/ratings.csv"
        self.assertNotIn("打断", final.read_text(encoding="utf-8-sig"))
        final.write_text("id,final_keep,reason\nF0001,1,usable\n", encoding="utf-8")
        report = review.score(self.out)
        self.assertEqual(report["false_rejections"], 1)
        self.assertEqual(report["confirmed_upper_s"], 0)
        self.assertEqual(review.read(self.out / "private/paired.json")[0]["preview_reason"], "打断")
        with self.assertRaises(FileExistsError):
            review.prepare([self.run], self.out)

    def test_missing_id_duplicate_or_non_binary_choice(self):
        path = self.root / "ratings.csv"
        for rows in ("", "P0001,1,\nP0001,1,", "P0001,2,", "P0099,1,", "P0001,1,a,b"):
            path.write_text("id,preview_keep,reason\n" + rows, encoding="utf-8")
            with self.assertRaises(ValueError):
                review.ratings(path, {"P0001"}, "preview")

    def test_attempt_must_have_two_local_outputs(self):
        with self.assertRaises(ValueError):
            review.prepare([self.run, self.run], self.out)
        (self.root / "escape.mp4").touch()
        self.history["outputs"]["28"]["images"][0]["filename"] = "../escape.mp4"
        review.write_json(self.run / "history.json", self.history)
        with self.assertRaisesRegex(ValueError, "raw"):
            review.prepare([self.run], self.out)
        del self.history["outputs"]["14"]
        review.write_json(self.run / "history.json", self.history)
        with self.assertRaisesRegex(ValueError, "Pass 1"):
            review.prepare([self.run], self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
