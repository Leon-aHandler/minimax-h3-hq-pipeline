"""Use real offline catalogs without touching live notes, feedback, weights or GPU."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from film_kb import KnowledgeBase
import film_school
import knowledge_creation as creation
import kb_workflow
import flow_omni
from run_two_pass import build_graph
from h3_preflight import preflight


class CreativeDirections(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = KnowledgeBase(library=ROOT / "knowledge", home=self.root, mode="lexical", auto_refresh=False)
        self.start = patch.object(kb_workflow, "_database", return_value=self.db)
        self.start.start()
        self.addCleanup(self.start.stop)

    def flow(self, prompt, **kwargs):
        return kb_workflow.flow_create(kb_workflow.Adviser(), True,
                                       dict(prompt=prompt, seconds=5, model="Omni 1.2 Flash", ratio="16:9", **kwargs))

    def test_validated_fields_only_and_edit_context(self):
        text = "柜员把钥匙递给客人，说“收好了。”"
        final, sheet = self.flow(text)
        self.assertEqual([v["ref"] for v in sheet["applied"]], ["staging.prop", "profiles.natural"])
        self.assertEqual(creation.spoken(final, "flow"), ["收好了。"])
        self.assertNotIn("knowledge/", final)
        again, repeated = self.flow(final)
        self.assertEqual(final, again)
        self.assertFalse(repeated["applied"])
        for item in sheet["applied"]:
            card = self.db.get(item["id"])
            ref = item["ref"]
            self.assertEqual(creation.direction(card, [ref]), item["direction"])
            for changes in ({"status": "failed"}, {"status": "draft"}, {"level": "K1"},
                            {"id": "forged"}, {"source": "local/copied.json"}, {"revision": "stale"}):
                self.assertIsNone(creation.direction(dict(card, **changes), [ref]))
            self.assertIsNone(creation.direction(card, []))

    def test_data_refresh_does_not_reuse_stale_catalog(self):
        lib = self.root / "film_v2.json"
        lib.write_bytes(film_school.LIBRARY.read_bytes())
        with patch.object(film_school, "LIBRARY", lib):
            first = self.db.search("staging.prop", stage="directing")["hits"][0]
            doc = json.loads(lib.read_bytes())
            self.assertEqual(film_school.library()["staging"]["prop"], doc["staging"]["prop"])
            doc["staging"]["prop"]["direction"] = "Keep the wrist visible."
            lib.write_text(json.dumps(doc), encoding="utf8")
            self.assertIsNone(creation.direction(first, ["staging.prop"]))
            self.assertEqual(film_school.library()["staging"]["prop"]["direction"], "Keep the wrist visible.")
            # A new workflow checks changes on its first search, including in the same Python process.
            updated = KnowledgeBase(library=ROOT / "knowledge", catalog=self.root, home=self.root / "idx",
                                    mode="lexical", auto_refresh=False)
            hit = updated.search("staging.prop", stage="directing")["hits"][0]
            self.assertEqual(creation.direction(hit, ["staging.prop"]), "Keep the wrist visible.")

    def test_single_speaker_and_silent_requests_keep_all_audio(self):
        text = ("integrated_multimodal_description: 手部特写，指尖按下按钮。\n\n"
                "overall_soundscape: Wind outside. No dialogue.\nnon_diegetic_music: None.")
        nodes = build_graph((960, 544), (1440, 832), 124, (1, 2), text)
        sheet = preflight(nodes)["knowledge_review"]
        self.assertEqual({v["ref"] for v in sheet["applied"]}, {"camera.insert", "staging.prop"})
        final = nodes["5"]["inputs"]["prompt"]
        self.assertEqual(text.split("overall_soundscape:")[1], final.split("overall_soundscape:")[1])
        self.assertNotIn("<d>", final)
        self.assertNotIn("knowledge_review", json.dumps(nodes))
        text = "他盯着门口问“你说的手部特写是什么？”"
        _, sheet = self.flow(text)
        self.assertNotIn("camera.insert", {v["ref"] for v in sheet["applied"]})

    def test_specific_opt_out_and_conflicts(self):
        wf = dict(width=720, aspect_ratio="16:9", total_frames=120, film=False, performance=False,
                  shots=[dict(id="A", seconds=5, prompt="她递给他一张纸，说“好。”",
                              edits=[{"in": 0, "out": 5, "frames": 120}])])
        job = flow_omni.compile_plan(wf, self.root)["A"]
        self.assertEqual(job["prompt"], wf["shots"][0]["prompt"])
        self.assertFalse(job["knowledge_review"]["applied"])
        for text, code in (("固定机位，随后推近。", "KB_CAMERA_CONFLICT"),
                           ("一镜到底，切到另一家店。", "KB_EDIT_CONFLICT"),
                           ("无对白，店员说“明天。”", "KB_SILENT_CONFLICT"),
                           ("他说“" + "现在就去" * 10 + "”", "KB_SPEECH_LOAD")):
            final, sheet = self.flow(text)
            self.assertEqual(final, text)
            self.assertIn(code, {c["code"] for c in sheet["checks"]})

    def test_negative_camera_and_performance_constraints_take_priority(self):
        for scene in ("不要手部特写，手指不能入镜。", "禁止使用过肩镜头。", "Avoid deep focus.", "仅拍脸，手指不能入镜。"):
            final, sheet = self.flow(scene)
            self.assertEqual(final, scene)
            self.assertIn("KB_EXPLICIT_LIMIT", {c["code"] for c in sheet["checks"]})
        for sound in ("The two voices overlap.", "两人同时说。", "Voice-over only."):
            text = ("integrated_multimodal_description: (S1) <d>[Chinese] 好。</d> (S2) <d>[Chinese] 行。</d>\n"
                    "overall_soundscape: " + sound + "\nnon_diegetic_music: None.")
            self.assertNotIn("acting", creation.targets({"prompt": text}, "h3"))
        for scene in ("过肩镜头", "No music. Over-the-shoulder shot."):
            self.assertIn("camera", creation.targets({"prompt": scene}, "flow"))

    def test_mixed_snapshot_fails_before_dispatch(self):
        first = self.db.search
        generation = iter(("A", "B"))
        with patch.object(self.db, "search", side_effect=lambda *a, **kw: dict(first(*a, **kw), snapshot=next(generation))):
            with self.assertRaisesRegex(ValueError, "知识库"):
                self.flow("指尖按下按钮。")

    def test_no_external_library_does_not_prune_user_index(self):
        self.start.stop()
        home = self.root / "clean"
        with (patch("film_kb.store.DEFAULT_LIBRARY", self.root / "missing"),
              patch("film_kb.store.ready", return_value=False),
              patch.dict(os.environ, {"FILM_KB_HOME": str(home), "FILM_KB_LIBRARY": ""})):
            final, review = self.flow("她把钥匙递给他。")
            self.assertEqual(review["applied"][0]["ref"], "staging.prop")
            self.assertFalse((home / "index.sqlite3").exists())
            self.assertTrue((home / "bundled/index.sqlite3").exists())


if __name__ == "__main__":
    unittest.main()
