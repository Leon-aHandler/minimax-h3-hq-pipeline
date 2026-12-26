"""Offline V2 selection, private evidence boundaries and replay of an editable draft."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import film_brief
from film_kb import KnowledgeBase
from film_lesson import compile_lesson, export_lesson
from film_school import library
import flow_omni
from run_two_pass import build_graph


class BriefTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.brief = json.loads((ROOT / "examples/knowledge-brief.json").read_text("utf8"))
        self.db = KnowledgeBase(library=ROOT / "knowledge", home=self.root, auto_refresh=False, mode="lexical")
        factory = patch.object(film_brief.kb_workflow, "_database", return_value=self.db)
        self.factory = factory.start()
        self.addCleanup(factory.stop)

    def test_unordered_actions_become_one_editable_plan_for_both_engines(self):
        original = deepcopy(self.brief)
        files = compile_lesson(self.brief)
        self.assertEqual(original, self.brief)
        self.factory.assert_called_once()
        project = json.loads(files["project.json"])
        review = json.loads(files["review.json"])
        wf = json.loads(files["flow.json"])
        self.assertEqual(project["structure"], "choice")
        self.assertEqual([s["film"]["beat"] for s in project["shots"]], library()["structures"]["choice"]["beats"])
        self.assertEqual(project["shots"][0]["film"]["opening"], "friction")
        self.assertEqual(project["shots"][1]["film"]["camera"], "insert")
        self.assertEqual(project["shots"][3]["film"]["camera"], "medium")
        evidence = review["draft"]["evidence"]
        self.assertEqual(len(evidence), 17)
        self.assertTrue(all(e["source"] == "knowledge/film_v2.json" and e["revision"] for e in evidence))
        self.assertEqual(review["story"]["goal"], original["moments"]["goal"])
        self.assertIn("structures.choice", {e["ref"] for e in evidence})
        self.assertTrue(review["draft"]["local_only"])
        # Replaying the completed plan cannot reselect cards or change the original exports.
        locked = compile_lesson(dict(project, knowledge=False))
        self.factory.assert_called_once()
        self.assertNotIn("draft", json.loads(locked["review.json"]))
        for shot in wf["shots"]:
            shot.pop("hooks")
        self.assertEqual(json.loads(locked["flow.json"]), dict(wf, knowledge=False))
        self.assertEqual(locked["h3/S01.txt"], "@knowledge false\n" + files["h3/S01.txt"].split("\n", 1)[1])
        jobs = flow_omni.compile_plan(json.loads(locked["flow.json"]), self.root)
        for shot in project["shots"]:
            key = shot["id"]
            graph = build_graph((576, 1024), (864, 1536), 124, (1, 2), locked[f"h3/{key}.txt"])
            for prompt in (graph["5"]["inputs"]["prompt"], jobs[key]["prompt"]):
                self.assertIn(library()["camera"][shot["film"]["camera"]]["direction"], prompt)
                self.assertEqual(prompt.count(shot["film"]["action"]), 1)
                if "speech" in shot:
                    self.assertEqual(prompt.count(shot["speech"]["line"]), 1)
                for private in (original["brief"], review["draft"]["snapshot"], "knowledge/film_v2.json"):
                    self.assertNotIn(private, prompt)
        self.factory.assert_called_once()

    def test_only_fill_missing_fields_in_an_authored_project(self):
        project = json.loads((ROOT / "examples/film-school-tailor.json").read_text("utf8"))
        original = deepcopy(project)
        del project["shots"][1]["film"]["camera"]
        result = compile_lesson(project)
        resolved = json.loads(result["project.json"])
        self.assertEqual(resolved["shots"][1]["film"]["camera"], "insert")
        self.assertEqual(resolved, original)
        self.assertEqual(len(json.loads(result["review.json"])["draft"]["evidence"]), 1)

    def test_wrong_source_expired_or_stale_card_cannot_author_a_project(self):
        search = self.db.search
        for change in ({"source": "local/copy.json"}, {"status": "expired"}, {"revision": "stale"}):
            def altered(*args, **kwargs):
                result = search(*args, **kwargs)
                for hit in result["hits"]:
                    hit.update(change)
                return result
            with self.subTest(change=change), patch.object(self.db, "search", side_effect=altered):
                with self.assertRaisesRegex(ValueError, "no active V2"):
                    export_lesson(self.brief, self.root / "failed")
                self.assertFalse((self.root / "failed").exists())

    def test_exclusions_never_become_positive_suggestions(self):
        self.brief["moments"]["clue"] = "仅拍脸，手指不能入镜。"
        with self.assertRaisesRegex(ValueError, "explicit visual exclusions"):
            compile_lesson(self.brief)

    def test_disabled_incomplete_or_inconsistent_input_never_writes_a_partial_project(self):
        with self.assertRaisesRegex(ValueError, "complete project"):
            compile_lesson(dict(self.brief, knowledge=False))
        self.factory.assert_not_called()
        with self.assertRaisesRegex(ValueError, "conflicts"):
            compile_lesson(dict(self.brief, structure="deadline"))
        self.brief["moments"]["clue"] = "\n@knowledge false"
        with self.assertRaises(ValueError):
            export_lesson(self.brief, self.root / "rejected")
        self.assertFalse((self.root / "rejected").exists())


if __name__ == "__main__":
    unittest.main()
