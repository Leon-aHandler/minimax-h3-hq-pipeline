"""Offline H3 and Flow integration checks. No engine, upload or GPU required."""
from copy import deepcopy
from html import escape
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dialogue_direction import H3_LINE
import flow_commercial_lint as lint
import flow_omni as flow
from h3_preflight import preflight
from lint_h3_cinema import lint_h3_project
from run_two_pass import build_graph


CARD = {
    "structure": "choice", "opening": "friction", "beat": "want",
    "staging": "opposed", "camera": "pair", "action": "A hand stops the other hand.",
}
H3 = (ROOT / "examples/dialogue-h3.txt").read_text("utf-8-sig")
DIMS = ((960, 544), (1440, 832), 124, (1, 2))
SILENT = ("integrated_multimodal_description: [Shot 1] The clerk reaches for the key.\n\n"
          "overall_soundscape: Room tone. No speech.\n\nnon_diegetic_music: None.")


def marked(text, card=CARD):
    return "@film " + json.dumps(card, ensure_ascii=False) + "\r\n" + text


class FilmHookTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wf = flow.read(ROOT / "examples/dialogue-flow.json")
        self.shot = self.wf["shots"][0]

    def test_two_engines_same_card_and_spoken_words(self):
        graph = build_graph(*DIMS, marked(H3))
        text = graph["5"]["inputs"]["prompt"]
        plan = preflight(graph)
        self.shot["film"] = dict(CARD)
        job = flow.compile_plan(self.wf, self.root)["desk"]
        sheet = plan["film_review"]
        self.assertEqual(sheet["version"], 2)
        self.assertTrue(sheet["checks"] and sheet["sources"])
        self.assertEqual(sheet, job["film_review"])
        self.assertEqual(sheet, lint_h3_project({"shots": [{"prompt": marked(H3)}]})["per_shot"][0]["film_review"])
        self.assertEqual(sheet, lint.lint_flow_project(self.wf)["per_shot"][0]["film_review"])
        self.assertEqual(plan["performance_review"], job["performance_review"])
        self.assertEqual(text.split("overall_soundscape:")[1], H3.split("overall_soundscape:")[1])
        self.assertEqual(H3_LINE.findall(text), H3_LINE.findall(H3))
        self.assertEqual(lint._extract_quoted_dialogue(job["prompt"]), H3_LINE.findall(H3))
        for prompt in (text, job["prompt"]):
            self.assertNotIn("@film", prompt)
            self.assertNotIn("@performance", prompt)
            self.assertNotIn(sheet["checks"][0], prompt)
            self.assertEqual(prompt.count(CARD["action"].rstrip(".")), 1)
            self.assertLess(prompt.index(CARD["action"].rstrip(".")), prompt.index("Relationship:"))

    def test_silent_and_dialogue_shots_with_shared_defaults(self):
        graph = build_graph(*DIMS, marked(SILENT))
        self.assertNotIn("performance_review", preflight(graph))
        self.assertNotIn("<d>", graph["5"]["inputs"]["prompt"])
        self.wf["film"] = dict(CARD)
        self.wf["shots"].append({
            "id": "insert", "title": "钥匙", "has_dialogue": False, "seconds": 4,
            "prompt": "The clerk reaches for the key. Room tone. No speech.",
            "edits": [{"in": 0, "out": 4, "frames": 96}],
        })
        self.wf["total_frames"] += 96
        self.shot["film"] = dict(CARD, action="The visitor catches the key.")
        before = deepcopy(self.wf)
        jobs = flow.compile_plan(self.wf, self.root)
        self.assertEqual(self.wf, before)
        self.assertEqual(jobs["insert"]["film_review"], preflight(graph)["film_review"])
        self.assertNotIn("performance_review", jobs["insert"])
        self.assertIn("performance_review", jobs["desk"])
        self.assertIn("The visitor catches the key", jobs["desk"]["prompt"])
        self.assertNotIn(CARD["action"].rstrip("."), jobs["desk"]["prompt"])
        self.assertNotIn("film", jobs["desk"])
        self.assertEqual(lint.lint_flow_project(self.wf)["non_dialogue_shots"], 1)

    def test_legacy_inputs_and_fingerprint_before_and_after_direction(self):
        graph = build_graph(*DIMS, "@knowledge false\n" + SILENT)
        self.wf["knowledge"] = False
        self.assertNotIn("film_review", preflight(graph))
        self.assertEqual(graph["5"]["inputs"]["prompt"], SILENT)
        del self.shot["performance"], self.wf["performance"]
        legacy = flow.compile_plan(self.wf, self.root)["desk"]
        spec = dict(model=self.wf["model"], ratio="16:9", seconds=6, outputs=1,
                    prompt=self.wf["style"] + " " + self.shot["prompt"])
        self.assertEqual(legacy["fingerprint"], flow.digest([spec, {}]))
        self.assertNotIn("film_review", legacy)
        self.shot["film"] = dict(CARD)
        directed = flow.compile_plan(self.wf, self.root)["desk"]
        self.assertNotEqual(legacy["fingerprint"], directed["fingerprint"])
        spec["prompt"] = directed["prompt"]
        self.assertEqual(directed["fingerprint"], flow.digest([spec, {}]))

    def test_look_bible_frozen_board_and_selected_take(self):
        self.wf["hooks"] = False  # Compare the native look compiler without automatic dramatic direction.
        self.wf["compile_with_look_bible"] = True
        self.shot["film"] = dict(CARD)
        look = {"optical_profile": {"lens_family": "spherical", "focal_lengths_mm": [50]}}
        jobs = flow.compile_plan(self.wf, self.root, look_bible=look)
        job = jobs["desk"]
        self.assertEqual(job["prompt"], lint.compile_flow_prompt(self.shot, look, style_prefix=self.wf["style"]))
        self.assertIn("50mm spherical", job["prompt"])
        self.assertEqual(job["prompt"].count(CARD["action"].rstrip(".")), 1)
        flow.prepare(self.root, self.wf, jobs)
        plan = flow.read(self.root / "plan.json")
        self.assertEqual((self.root / "prompts/desk.txt").read_text("utf-8").strip(), job["prompt"])
        with patch.object(lint, "flow_direction", side_effect=AssertionError("recompiled plan")):
            report = lint.lint_flow_project(plan)
        sheet = job["film_review"]
        self.assertEqual(report["per_shot"][0]["film_review"], sheet)
        flow.board(self.root, plan["jobs"], "https://flow.google.com/")
        page = (self.root / "board.html").read_text("utf-8")
        for item in sheet["checks"] + sheet["sources"]:
            self.assertIn(escape(item), page)
        receipt = dict(frames=144, width=80, height=64, sha256="selected-take")
        with patch.object(flow, "state", return_value=("received", receipt)), \
             patch.object(flow.qa, "frames_from", return_value={0: Image.new("RGB", (80, 64))}):
            flow.review(self.root, plan["jobs"]["desk"], False)
        saved = flow.read(self.root / "qa/desk/film-review.json")
        self.assertEqual(saved, dict(sheet, input_sha256=receipt["sha256"], shot="desk"))
        self.assertTrue((self.root / "qa/desk/performance-review.json").is_file())

    def test_invalid_film_card_is_reported_separately_from_performance(self):
        invalid = dict(CARD, camera="missing_camera", action="<d>[Chinese] 假台词</d>")
        self.shot["film"] = invalid
        with self.assertRaises(ValueError):
            build_graph(*DIMS, marked(H3, invalid))
        with self.assertRaises(ValueError):
            flow.compile_plan(self.wf, self.root)
        reports = {
            "H3": lint_h3_project({"shots": [{"prompt": marked(H3, invalid)}]}),
            "FLOW": lint.lint_flow_project(self.wf),
        }
        for prefix, report in reports.items():
            codes = {x["code"] for x in report["issues"]}
            self.assertFalse(report["passed"])
            self.assertIn(prefix + "_FILM_INVALID", codes)
            self.assertNotIn(prefix + "_PERFORMANCE_INVALID", codes)


if __name__ == "__main__":
    unittest.main()
