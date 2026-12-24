"""No network, weights, model startup, rendering or media files required."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dialogue_direction as d
import flow_commercial_lint as lint
import flow_omni as flow
from h3_checkpoint import split_graph
from h3_preflight import preflight
from h3_variants import variant_graph
from lint_h3_cinema import lint_h3_project
from run_two_pass import build_graph
from run_two_pass_fl2va import build_fl2va_two_pass_graph

H3 = (ROOT / "examples/dialogue-h3.txt").read_text("utf-8")
DIMS = ((960, 544), (1440, 832), 124, (1, 2))


class DialogueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wf = flow.read(ROOT / "examples/dialogue-flow.json")
        self.shot = self.wf["shots"][0]

    def test_shared_book_and_lines(self):
        book = d.library()
        self.assertEqual(len(book["rules"]), 8)
        self.assertEqual(len(book["sources"]), 12)
        used = {s for r in book["rules"].values() for s in r["sources"]}
        self.assertEqual(used, set(book["sources"]))
        graph = build_graph(*DIMS, H3)
        text = graph["5"]["inputs"]["prompt"]
        self.assertNotIn("@performance", text)
        self.assertEqual(d.H3_LINE.findall(text), d.H3_LINE.findall(H3))
        self.assertEqual(text.split("overall_soundscape:")[1], H3.split("overall_soundscape:")[1])
        out = flow.compile_plan(self.wf, self.root)["desk"]
        self.assertEqual(preflight(graph)["performance_review"], out["performance_review"])
        self.assertEqual(lint._extract_quoted_dialogue(out["prompt"]), d.H3_LINE.findall(text))
        self.assertNotIn("复听", text + out["prompt"])
        self.assertNotIn("<d>", out["prompt"])
        self.assertEqual(out["prompt"].count("Only one voice"), 1)

    def test_h3_legacy_and_marked_single_line(self):
        original = (ROOT / "prompts/rainy-car-dialogue-v1.txt").read_text("utf-8-sig")
        nodes = build_graph(*DIMS, original)
        self.assertEqual(nodes["5"]["inputs"]["prompt"], original)
        self.assertNotIn("performance_review", preflight(nodes))
        for name in d.library()["profiles"]:
            text, sheet = d.h3_prompt(f"@performance {name}\r\n" + original)
            self.assertEqual(sheet["profile"], name)
            self.assertEqual(d.H3_LINE.findall(text), d.H3_LINE.findall(original))
            self.assertEqual(d.h3_prompt(text), (text, None))

    def test_h3_guides_and_checkpoint(self):
        nodes = build_fl2va_two_pass_graph(*DIMS, H3, "a.png", "b.png", keep_pass1_mp4=True)
        self.assertEqual(nodes["5"]["inputs"]["first_frame"], ["30", 0])
        preview, resume = split_graph(nodes, {})
        self.assertIn("performance_review", preflight(nodes))
        self.assertEqual(preview["900"]["inputs"]["signature"], resume["901"]["inputs"]["signature"])
        self.assertNotIn("@performance", preview["5"]["inputs"]["prompt"])
        for mode, names, prefix in [("control", ["clip.mp4"], ""), ("reference", ["a.png"], "<Picture 1> ")]:
            graph = variant_graph(mode, names, H3.replace("[Shot 1]", prefix + "[Shot 1]"), *DIMS, 0.35)
            self.assertIn("performance_review", preflight(graph))
            self.assertIn(prefix + "[Shot 1]", graph["5"]["inputs"]["prompt"])

    def test_bad_cards_fail_before_generation(self):
        for bad in ["unknown", {"turns": []}, {"turns": [{"speaker":"A","stress":"不存在"},{"speaker":"B"}]},
                    {"action":"<d>[Chinese] wrong</d>"}, {"turns": [{"speaker":"A"}, {}]}, {"profiel":"typo"}]:
            with self.subTest(card=bad):
                self.shot["performance"] = bad
                raw = "@performance " + json.dumps(bad) + "\n" + H3.split("\n", 1)[1]
                with self.assertRaises(ValueError):
                    build_graph(*DIMS, raw)
                with self.assertRaises(ValueError):
                    flow.compile_plan(self.wf, self.root)
                self.assertTrue(any(x["code"] == "H3_PERFORMANCE_INVALID"
                                    for x in lint_h3_project({"shots":[{"prompt":raw}]})["issues"]))
                self.assertTrue(any(x["code"] == "FLOW_PERFORMANCE_INVALID"
                                    for x in lint.lint_flow_project(self.wf)["issues"]))

    def test_silent_and_malformed_speech(self):
        for text in ("@performance natural\n" + H3, H3.replace("</d>", ""), H3.replace("overall_soundscape:", "")):
            with self.assertRaises(ValueError):
                d.h3_prompt(text)
        for prompt in ("No voices.", "“Missing close", '"Valid" “then incomplete'):
            with self.assertRaises(ValueError):
                d.flow_shot({"prompt": prompt, "performance":"wry"})
        for silent in ({"prompt":"Room tone."}, {"prompt":"Room tone.", "has_dialogue":False},
                       {"prompt":"“Line”", "has_dialogue":True, "performance":False}):
            self.assertEqual(d.flow_shot(silent, "natural"), silent)
        with self.assertRaises(ValueError):
            d.flow_shot({"has_dialogue": False, "performance":"pressure"})

    def test_flow_legacy_fingerprint_and_inheritance(self):
        self.wf["knowledge"] = False
        del self.shot["performance"]
        del self.wf["performance"]
        legacy = flow.compile_plan(self.wf, self.root)["desk"]
        spec = dict(model=self.wf["model"], ratio="16:9", seconds=6, outputs=1,
                    prompt=self.wf["style"] + " " + self.shot["prompt"])
        self.assertEqual(legacy["fingerprint"], flow.digest([spec, {}]))
        self.assertNotIn("performance_review", legacy)
        self.wf["performance"] = "pressure"
        directed = flow.compile_plan(self.wf, self.root)["desk"]
        self.assertNotEqual(legacy["fingerprint"], directed["fingerprint"])
        self.assertEqual(directed["performance_review"]["profile"], "pressure")
        self.shot["performance"] = False
        self.assertEqual(flow.compile_plan(self.wf, self.root)["desk"]["fingerprint"], legacy["fingerprint"])

    def test_look_bible_and_frozen_plan(self):
        self.wf["knowledge"] = False
        self.wf["compile_with_look_bible"] = True
        before = deepcopy(self.wf)
        jobs = flow.compile_plan(self.wf, self.root, look_bible={})
        self.assertEqual(self.wf, before)
        j = jobs["desk"]
        self.assertEqual(j["prompt"], lint.compile_flow_prompt(self.shot, {}, style_prefix=self.wf["style"]))
        self.assertEqual(j["prompt"].count("Only one voice"), 1)
        self.assertEqual(j["edits"], self.shot["edits"])
        flow.prepare(self.root, self.wf, jobs)
        plan = flow.read(self.root / "plan.json")
        with patch.object(d, "library", side_effect=AssertionError("recompiled a locked plan")):
            self.assertTrue(lint.lint_flow_project(plan)["passed"])
            self.assertEqual(flow.state(self.root, j)[0], "ready")
        self.assertEqual((self.root / "prompts/desk.txt").read_text("utf-8").strip(), j["prompt"])
        self.assertIn(j["performance_review"]["focus"], j["check"])

    def test_review_sheet_tracks_selected_take(self):
        job = flow.compile_plan(self.wf, self.root)["desk"]
        receipt = dict(frames=144, width=80, height=64, sha256="example")
        with patch.object(flow, "state", return_value=("received", receipt)), \
             patch.object(flow.qa, "frames_from", return_value={0:Image.new("RGB",(80,64))}):
            flow.review(self.root, job, False)
        saved = flow.read(self.root / "qa/desk/performance-review.json")
        self.assertEqual(saved["input_sha256"], "example")
        self.assertEqual(len(saved["checks"]), 8)


if __name__ == "__main__":
    unittest.main()
