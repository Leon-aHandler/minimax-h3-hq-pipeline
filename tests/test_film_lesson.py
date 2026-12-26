"""Exercise the shared short-film export using temporary directories and CPU checks."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dialogue_direction import H3_LINE
import film_lesson as lesson
from film_school import library
import flow_commercial_lint as commercial
import flow_omni as flow
from h3_preflight import preflight
from lint_h3_cinema import lint_h3_project
from run_two_pass import build_graph

PROJECT = ROOT / "examples/film-school-tailor.json"


class FilmLessonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "lesson"
        self.project = flow.read(PROJECT)

    def test_native_sources_round_trip_and_agree_at_preflight(self):
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/film_lesson.py"),
                        str(PROJECT), "--out-dir", str(self.out)], check=True)
        wf = flow.read(self.out / "flow.json")
        review = flow.read(self.out / "review.json")
        looks = wf["look_bible"]
        jobs = flow.compile_plan(wf, self.out, look_bible=looks)
        self.assertEqual(list(jobs), ["S01", "S02", "S03", "S04", "S05"])
        self.assertEqual(wf["total_frames"], 528)
        self.assertEqual(review["total_frames"], 528)
        self.assertEqual(review["duration_seconds"], 22)
        self.assertEqual(review["story"], self.project["story"])
        self.assertEqual([j["film"]["beat"] for j in wf["shots"]], library()["structures"]["choice"]["beats"])
        self.assertEqual(wf["shots"][0]["film"]["opening"], "friction")
        self.assertEqual([j["has_dialogue"] for j in wf["shots"]], [True, False, True, False, True])
        h3 = review["h3"]
        self.assertEqual(h3["frames"], 124)
        for width, height in (h3["pass1"], h3["pass2"]):
            self.assertEqual(width * 16, height * 9)
            self.assertEqual((width % 32, height % 32), (0, 0))

        h3_shots = []
        boundaries = [0, 120, 180, 300, 408, 528]
        for i, row in enumerate(review["shots"]):
            sid = row["id"]
            job = jobs[sid]
            raw = (self.out / row["h3_prompt"]).read_text("utf-8")
            h3_shots.append({"id": sid, "prompt": raw, "frames": h3["frames"]})
            self.assertTrue(raw.startswith("@knowledge "))
            self.assertEqual(json.loads(raw.splitlines()[0][11:])["hooks"], wf["shots"][i]["hooks"])
            self.assertEqual(json.loads(raw.splitlines()[1][6:]), wf["shots"][i]["film"])
            nodes = build_graph(h3["pass1"], h3["pass2"], h3["frames"], (1, 2), raw)
            report = preflight(nodes)
            self.assertEqual(report["warnings"], [])
            self.assertEqual(report["film_review"], row["film_review"])
            self.assertEqual(job["film_review"], row["film_review"])
            self.assertEqual(job.get("performance_review"), report.get("performance_review"))
            text = nodes["5"]["inputs"]["prompt"]
            action = row["film_review"]["action"]
            for prompt in (text, job["prompt"]):
                self.assertEqual(prompt.count(action), 1)
                self.assertNotIn(row["check"], prompt)
                self.assertNotIn("@film", prompt)
                self.assertNotIn("@performance", prompt)
            self.assertEqual(job["seconds"], 6)
            edit = job["edits"][0]
            start, stop = boundaries[i:i + 2]
            self.assertEqual(row["edit_frames"], stop - start)
            self.assertEqual((edit["in"], edit["out"], edit["frames"]), (0, (stop - start) / 24, stop - start))
            self.assertEqual((row["start_frame"], row["stop_frame"]), (start, stop))
            lines = [row["speech"]["line"]] if row["speech"] else []
            self.assertEqual(H3_LINE.findall(text), lines)
            self.assertEqual(commercial._extract_quoted_dialogue(job["prompt"]), lines)
            self.assertEqual([cue[2] for cue in edit.get("subs", [])], lines)
            self.assertEqual("@performance" in raw, bool(lines))
        self.assertEqual(len(h3_shots), 5)
        self.assertTrue(lint_h3_project({"shots": h3_shots}, look_bible=looks)["passed"])
        timeline = flow.plan_timeline(jobs, wf["width"])
        self.assertEqual(timeline["total_frames"], 528)
        report = commercial.lint_flow_project(wf, look_bible=looks, timeline=timeline)
        self.assertTrue(report["passed"], report["issues"])
        self.assertFalse(any("UNIFORM" in issue["code"] for issue in report["issues"]))

    def test_edit_frames_bounds_defaults_and_dialogue_window(self):
        for index, invalid in ((1, 0), (1, -1), (1, True), (1, 120.0), (1, 121), (0, 119)):
            bad = deepcopy(self.project)
            bad["shots"][index]["edit_frames"] = invalid
            with self.subTest(index=index, frames=invalid), self.assertRaises(ValueError):
                lesson.compile_lesson(bad)
        del self.project["shots"][1]["edit_frames"]
        self.project["shots"][3]["edit_frames"] = 1
        files = lesson.compile_lesson(self.project)
        wf = json.loads(files["flow.json"])
        self.assertEqual(wf["total_frames"], 481)
        self.assertEqual(wf["shots"][1]["edits"][0]["frames"], 120)
        self.assertEqual(wf["shots"][3]["edits"][0]["out"], 1 / 24)
        self.assertEqual(json.loads(files["review.json"])["shots"][-1]["stop_frame"], 481)

    def test_idempotent_export_refuses_to_overwrite_notes_or_mix_versions(self):
        before = deepcopy(self.project)
        lesson.export_lesson(self.project, self.out)
        lesson.export_lesson(self.project, self.out)
        self.assertEqual(before, self.project)
        review = self.out / "review.json"
        review.write_text("保留审片笔记", encoding="utf-8")
        missing = self.out / "h3/S01.txt"
        missing.unlink()
        with self.assertRaises(FileExistsError):
            lesson.export_lesson(self.project, self.out)
        self.assertEqual(review.read_text("utf-8"), "保留审片笔记")
        self.assertFalse(missing.exists())

    def test_rejects_traversal_duplicate_ids_and_bad_story_order(self):
        for invalid in ("../outside", r"..\outside", "S01", "C:/absolute"):
            bad = deepcopy(self.project)
            bad["shots"][1]["id"] = invalid
            with self.subTest(shot_id=invalid), self.assertRaises(ValueError):
                lesson.export_lesson(bad, self.out)
        with self.assertRaises(ValueError):
            lesson.export_lesson(self.project, self.out / ".." / "redirected")
        for key, value in (("beat", "payoff"), ("opening", "friction")):
            bad = deepcopy(self.project)
            bad["shots"][1]["film"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                lesson.export_lesson(bad, self.out)
        self.assertFalse(self.out.exists())

    def test_invalid_dialogue_and_divergent_engines_fail_before_export(self):
        bad = deepcopy(self.project)
        bad["shots"][0]["speech"]["line"] += "\n<d>[Chinese] 多出的台词</d>"
        with self.assertRaises(ValueError):
            lesson.export_lesson(bad, self.out)
        with patch.object(lesson, "flow_direction", side_effect=lambda shot: dict(shot, film_review={})):
            with self.assertRaisesRegex(ValueError, "review sheets differ"):
                lesson.export_lesson(self.project, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
