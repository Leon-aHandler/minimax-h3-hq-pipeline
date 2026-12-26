"""No cloud, GPU or live user data. Exercise shot decisions against the actual V2 catalogs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import drama_hooks as hooks
from film_kb import KnowledgeBase
import film_lesson
import flow_omni
from h3_preflight import preflight
import kb_workflow
from knowledge_creation import spoken
from run_two_pass import build_graph

DIMS = ((960, 544), (1440, 832), 124, (1, 2))


class DramaHooks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.db = KnowledgeBase(library=ROOT / "knowledge", home=self.home, auto_refresh=False, mode="lexical")
        self.factory = patch.object(kb_workflow, "_database", return_value=self.db)
        self.factory.start()
        self.addCleanup(self.factory.stop)
        self.lib = hooks.Library(self.db)

    def design(self, text, **kwargs):
        return hooks.design(self.lib, dict(prompt=text, seconds=5, **kwargs), "flow")

    def test_catalog_and_natural_language_ranking(self):
        self.assertEqual({c["film"]["module"] for c in self.lib.cards.values()}, {
            "taxonomy", "dialogue", "sfx", "music", "pairing", "timing", "failure", "validation"})
        self.assertGreaterEqual(len(self.lib.cards), 40)
        for ref in self.lib.cards:
            self.assertEqual(ref, self.db.search(ref)["hits"][0]["id"])
        choice = self.lib.choose(["DH-OBSTACLE", "DH-CLUE"], "开场当面受阻，有人阻止他拿票。")
        self.assertIn(choice, ("DH-OBSTACLE", "DH-CLUE"))
        self.assertTrue(self.lib.cache)

    def test_weak_forged_and_rejected_cards_never_drive_creation(self):
        card = self.lib.cards["DH-DETAIL"]
        self.db.feedback(card["id"], "failed", revision=card["revision"])
        library = hooks.Library(self.db)
        self.assertNotIn(card["id"], library.cards)
        with self.assertRaises(ValueError):
            hooks.Library(self.db, self.lib.snapshot)
        for change in ({"revision": "stale"}, {"status": "expired"}, {"level": "K1"},
                       {"source": "local/copied.json"}, {"engine": "flow"}):
            with patch.object(self.db, "hook_candidates", return_value=("new", [dict(card, **change)])):
                self.assertFalse(hooks.Library(self.db).cards)

    def test_original_dialogue_and_nonspoken_track_are_preserved(self):
        raw = ("integrated_multimodal_description: 妹妹突然按住车票。 (S1) <d>[Chinese] 别回头！</d>\n\n"
               "overall_soundscape: 门外响起敲门声。\n\nnon_diegetic_music: None.")
        graph = build_graph(*DIMS, raw)
        sheet = preflight(graph)["knowledge_review"]
        plan = sheet["hooks"]
        final = graph["5"]["inputs"]["prompt"]
        self.assertEqual(spoken(final, "h3"), ["别回头！"])
        self.assertEqual(final.partition("overall_soundscape:")[2], raw.partition("overall_soundscape:")[2])
        self.assertEqual([c["ref"] for c in plan["cues"] if c["channel"] == "audio"], ["DH-WARNING"])
        self.assertEqual({c["channel"] for c in plan["cues"]}, {"story", "audio", "visual"})
        self.assertIn("HOOK_DENSITY", {c["code"] for c in plan["checks"]})
        self.assertNotIn("DH-", json.dumps(graph))
        for cue in plan["cues"]:
            self.assertEqual(final.count(cue["direction"]), 1)
        self.assertEqual(preflight(graph)["knowledge_review"], sheet)
        disabled = build_graph(*DIMS, '@knowledge {"hooks":false}\n' + raw)
        self.assertFalse(preflight(disabled)["knowledge_review"]["hooks"]["enabled"])
        self.assertNotIn(hooks.DIRECTIONS["DH-WARNING"], disabled["5"]["inputs"]["prompt"])

    def test_negations_and_voice_protection(self):
        for text in ("禁止摔门。", "不要有巨响。", "严禁突然安静。", "无敲门声。", "No ticking.",
                     "No sound. A key clicks.", "完全无声，门外传来脚步声。"):
            with self.subTest(text=text):
                plan = self.design(text)
                self.assertFalse(plan["audio_allowed"])
                self.assertFalse([c for c in plan["cues"] if c["channel"] == "audio"])
        for text in ("不要揭晓真相。", "不要出现结尾悬念。", "不要出现倒计时。"):
            plan = self.design(text)
            self.assertFalse(plan["cues"])
            self.assertIs(hooks.carry(plan), False)
        self.assertTrue(self.design("No music. A key clicks.")["audio_allowed"])
        self.assertFalse(self.design("No dialogue. Sign “谁？”", has_dialogue=False)["cues"])

    def test_spoken_hooks_use_the_original_line(self):
        for key, line in (
            ("IDENTITY", "原来你是董事长。"), ("RELATION", "他不是我的父亲。"), ("WARNING", "别动！"),
            ("ORDER", "不许进来。"), ("HURT", "我再也不想见到你。"), ("UNFINISHED", "其实我……"),
            ("TIMER", "只剩三秒！"), ("PARADOX", "他明明已经走了。"), ("QUESTION", "钥匙呢？"),
        ):
            with self.subTest(line=line):
                plan = self.design(f"哥哥看向妹妹。“{line}”", has_dialogue=True)
                self.assertEqual([c["ref"] for c in plan["cues"]], ["DH-" + key])
        self.assertFalse(self.design("“这不是我的书。”", has_dialogue=True)["cues"])

    def test_sound_sources_pairing_and_existing_music(self):
        for key, text, pairing in (
            ("OFFSCREEN", "画外响起一声汽笛。", "LEAD"), ("IMPACT", "玻璃碎了。", "SYNC"),
            ("QUIET", "厨房突然安静下来。", None), ("BREATH", "一声吞咽。", None),
            ("BREATH", "声画反差，镜中笑着，能听到喘息。", "CONTRAST"),
            ("DETAIL", "按钮咔哒一声。", "SYNC"), ("MOTIF", "同一段提示音再次响起。", None),
            ("SPACE", "脚步声由远及近。", None), ("ASYMMETRY", "只有观众听到传真声。", "LEAD"),
        ):
            with self.subTest(text=text):
                cue, = self.design(text)["cues"]
                self.assertEqual(cue["ref"], "DH-" + key)
                self.assertEqual(cue.get("pairing"), "DH-" + pairing if pairing else None)
        timeline = dict(clips=[dict(frames=120, has_dialogue=True), dict(frames=120)])
        refs = lambda: {c["ref"] for c in hooks.plan_post(timeline)["cues"]}
        music = {"DH-MUSIC-DIP", "DH-MUSIC-RETURN"}
        self.assertFalse(music & refs())
        timeline["post"] = dict(bgm=dict(path="existing.wav"))
        self.assertTrue(music <= refs())
        timeline["hooks"] = dict(audio=False)
        self.assertFalse(music & refs())

    def test_production_density_and_endpoints(self):
        project = json.loads((ROOT / "examples/drama-hook-brief.json").read_text("utf8"))
        files = film_lesson.compile_lesson(project)
        report = json.loads(files["review.json"])
        self.assertEqual(report["hook_arc"]["question"], project["story"]["hook_question"])
        timeline = report["hook_arc"]["timeline"]
        self.assertEqual({t["shot"] for t in timeline}, {"S01", "S03", "S05"})
        self.assertTrue(all(0 <= c["start_frame"] < c["end_frame"] <= report["total_frames"] for c in timeline))
        wf = json.loads(files["flow.json"])
        jobs = flow_omni.compile_plan(wf, self.home)
        for row in report["shots"]:
            graph = build_graph(*DIMS, files[row["h3_prompt"]])
            h3 = preflight(graph)["knowledge_review"]["hooks"]
            flow = jobs[row["id"]]["knowledge_review"]["hooks"]
            self.assertEqual(h3["cues"], flow["cues"])
            self.assertEqual(row["hooks"]["cues"], flow["cues"])
        self.assertEqual(report["hook_arc"]["resolution"], "S05")
        timeline = flow_omni.plan_timeline(jobs, 1080)
        self.assertNotIn("direction", json.dumps(timeline))
        self.assertTrue(timeline["clips"][0]["hooks"]["cues"])
        self.assertFalse(timeline["clips"][1]["hooks"])
        self.assertNotIn("hook_arc", json.loads(film_lesson.compile_lesson(dict(project, hooks=False))["review.json"]))

    def test_trim_retime_density_and_audio_lock(self):
        case = self.design("画外敲门声，门外响起脚步声。")
        data = hooks.carry(case, 0., 2., 1.)
        self.assertIn("DH-LEAD", {c["ref"] for c in data["cues"]})
        self.assertLessEqual(max(c["end"] for c in data["cues"]), .15)
        self.assertFalse(hooks.carry(case, 1., 2.)["cues"])
        clip = dict(frames=120, hooks=dict(role="middle", source_time=True, cues=[
            dict(ref="DH-DETAIL", start=2., end=2.6, db=100, direction="private")
        ]), **{"in": 0., "out": 10.})
        post = hooks.plan_post(dict(clips=[clip], fps=24))
        self.assertAlmostEqual(post["cues"][0]["start"], .92)
        self.assertEqual(post["cues"][0]["db"], -2.)
        self.assertNotIn("private", str(post))
        self.assertFalse(hooks.plan_post(dict(clips=[clip], hooks={"audio": False}))["cues"])
        self.assertFalse(hooks.plan_post(dict(clips=[clip], knowledge=False))["enabled"])

    def test_disabled_and_legacy_timeline_cannot_reactivate_hooks(self):
        self.factory.stop()
        with patch.object(kb_workflow, "_database", side_effect=AssertionError("unexpected retrieval")):
            old = {"A": dict(knowledge_review={"version": 1}, edits=[{"in": 0, "out": 4, "frames": 96}])}
            timeline = flow_omni.plan_timeline(old, 1080)
            self.assertFalse(hooks.plan_post(timeline)["enabled"])
        for option in ({"role": "override"}, {"audio": 1}, {"url": "none"}, {"seconds": -1}):
            with self.assertRaises(ValueError):
                hooks.options(option)


if __name__ == "__main__":
    unittest.main()
