"""Exercise all library entries and the boundary between prompts and review."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from film_school import direct, episode_checks, flow_direction, h3_direction, library
from lint_h3_cinema import lint_h3_project


BASE = dict(structure="choice", opening="friction", beat="want", staging="opposed", camera="pair")
SCENE = ("integrated_multimodal_description: [Shot 1] A child reaches for the key.\n\n"
         "overall_soundscape: Quiet room tone.\n\nnon_diegetic_music: None.")


class FilmSchoolTests(unittest.TestCase):
    def test_each_choice_is_renderable(self):
        book = library()
        for key, rule in book["structures"].items():
            for beat in rule["beats"]:
                hints, sheet = direct(dict(BASE, structure=key, beat=beat))
                self.assertIn(book["beats"][beat]["direction"], hints)
                self.assertEqual(sheet["beat"], beat)
        for field, category in (("opening", "openings"), ("staging", "staging"), ("camera", "camera")):
            for key, rule in book[category].items():
                hints, sheet = direct(dict(BASE, **{field: key}))
                self.assertIn(rule["direction"], hints)
                self.assertTrue(set(rule["sources"]) <= set(sheet["sources"]))
        self.assertEqual(h3_direction(SCENE), (SCENE, None))

    def test_benchmarks_never_change_prompt(self):
        baseline, _ = direct(BASE)
        for key, rule in library()["benchmarks"].items():
            hints, sheet = direct(dict(BASE, benchmark=key))
            self.assertEqual(hints, baseline)
            self.assertIn(rule["check"], sheet["checks"][-1])
            self.assertIn(rule["label"], sheet["checks"][-1])

    def test_episode_questions_order_and_opt_out(self):
        stages = dict(ending="下一步？", setup="谁先看见？", emotion="哪一刻松手？",
                      motive="为何停下？", opening="先看谁？")
        item = dict(label="测试剧 · 第1集", check="改变了什么？", sources=["R01"], checks_by_stage=stages)
        card = dict(BASE, benchmark="test01")
        plain, base = direct(BASE)
        with patch.dict(library()["benchmarks"], test01=item):
            direction, sheet = direct(card)
            self.assertEqual(direction, plain)
            self.assertEqual(sheet["checks"], base["checks"] + [
                "开场设计 · 先看谁？", "人物动机 · 为何停下？", "情绪变化 · 哪一刻松手？",
                "反转铺垫 · 谁先看见？", "单集结尾 · 下一步？", "测试剧 · 第1集 · 改变了什么？",
            ])
            cleared = flow_direction({"prompt": "A key.", "film": {"benchmark": None}}, card)
            self.assertEqual(cleared["film_review"], base)
            self.assertEqual(direct(dict(card, benchmark="family"))[1]["checks"][:-1], base["checks"])

    def test_episode_validation(self):
        valid = dict(opening="一", motive="二", emotion="三", setup="四", ending="五")
        for invalid in (None, [], {}, dict(valid, extra="六"), dict(valid, motive=1),
                        dict(valid, emotion="  "), dict(valid, setup="甲\n乙")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "test01.checks_by_stage"):
                episode_checks({"checks_by_stage": invalid}, "test01")
        with self.assertRaisesRegex(ValueError, "Unknown film fields"):
            direct(dict(BASE, checks_by_stage=valid))

    def test_defaults_per_shot_opt_out_and_frozen_plan(self):
        raw = {"prompt": "A counter.", "film": {"opening": None, "beat": "block"}}
        shot = flow_direction(raw, BASE)
        self.assertNotIn("opening", shot["film_review"])
        self.assertEqual(shot["film_review"]["beat"], "block")
        self.assertEqual(flow_direction(shot, BASE), shot)
        self.assertEqual(flow_direction(dict(raw, film=False), BASE), {"prompt": raw["prompt"]})
        self.assertEqual(raw["film"]["beat"], "block")

    def test_incompatible_or_ambiguous_card(self):
        for extra in [{"beat": "split"}, {"extra": 1}, {"camera": []}, {"action": "overall_soundscape:"},
                      {"action": "“对白”"}, {"action": "<d>line"}, {"action": "@performance natural"},
                      {"action": "jump\naway"}, {"action": "[Shot 2] new scene"}]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                direct(dict(BASE, **extra))
        line = "@film " + json.dumps(BASE) + "\n"
        for text in (line + line + SCENE, SCENE + "\n" + line, line + "bad", line + SCENE * 2):
            with self.assertRaises(ValueError):
                h3_direction(text)

    def test_retrieval_directive_does_not_pollute_lint_or_require_database(self):
        text = '@knowledge {"query":"第一集起笔"}\n@film ' + json.dumps(BASE) + "\n" + SCENE
        report = lint_h3_project(dict(shots=[dict(prompt=text)]))
        self.assertTrue(report["passed"], report["issues"])
        self.assertEqual(report["per_shot"][0]["film_review"], direct(BASE)[1])


if __name__ == "__main__":
    unittest.main()
