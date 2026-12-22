"""CPU-only unit tests for Google Flow commercial cinema linter & prompt compiler."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flow_commercial_lint as lint


def _sample_look_bible() -> dict:
    return {
        "schema_version": "1.1-commercial",
        "project_id": "coffee-hero-30s",
        "title": "Morning Roast Commercial",
        "narrative_profile": "commercial_hero_30s",
        "optical_profile": {
            "delivery_aspect_ratio": "9:16",
            "lens_family": "vintage_spherical_prime",
            "focal_lengths_mm": [35, 50, 85],
            "depth_of_field_policy": "T2.8 for product hero, T4 for kitchen wide",
            "highlight_rolloff": "soft_print_shoulder",
            "halation_level": "subtle_warm",
            "film_grain_level": "fine_luma_35mm",
        },
        "lighting_rules": {
            "motivated_sources": [
                "5200K morning window key light from camera left",
                "2900K warm copper espresso bar practical",
            ],
            "default_key_to_fill_ratio": "4:1",
            "negative_fill_policy": "Keep dark walnut shadow side unlit for shape and contrast.",
        },
        "color_script": [
            {
                "act_id": "ACT_1",
                "shot_ids": ["S01", "S02"],
                "dominant_60": "warm matte ceramic and morning linen",
                "secondary_30": "deep walnut timber shadows",
                "accent_10": "amber crema and brushed brass",
                "brand_color_lock": ["#C86A2B", "#1F1915"],
            }
        ],
        "texture_lock_en": "35mm spherical lens rendering, natural skin texture, tactile ceramic glaze, subtle film grain, warm halation.",
        "forbidden_buzzwords": ["luxury vibes"],
        "post_display_prep": {
            "print_curve_preset": "commercial_warm_lifestyle",
            "allow_unsharp_mask": False,
        },
    }


def _clean_workflow() -> dict:
    return {
        "name": "Clean Commercial 30s",
        "model": "Veo 3.1",
        "aspect_ratio": "9:16",
        "fps": 24,
        "width": 1080,
        "total_frames": 264,
        "budget_cap_credits": 120,
        "style": "Vertical 9:16 live-action commercial photography, 50mm spherical lens, 5200K morning window sidelight with negative fill. No background music or score. No on-screen text, captions, subtitles, or watermarks.",
        "shots": [
            {
                "id": "S01",
                "title": "Steam Rise",
                "seconds": 4,
                "prompt": "Locked tripod close-up on a dark matte ceramic cup as fresh espresso pours. Natural steam curls through morning window light. Quiet ceramic clink and pour sound. No speech.",
                "edits": [{"in": 0.0, "out": 2.0, "frames": 48}],
            },
            {
                "id": "S02",
                "title": "Barista Line",
                "seconds": 6,
                "prompt": "Slow push-in medium close-up on the barista wiping the portafilter. She smiles and speaks calmly: \"第一口热香，留给清晨。\" Soft espresso machine hiss.",
                "edits": [{"in": 0.2, "out": 4.2, "frames": 96, "subs": [[0.5, 3.5, "第一口热香，留给清晨。"]]}],
            },
            {
                "id": "S03",
                "title": "Hand Pour",
                "seconds": 4,
                "prompt": "Locked tabletop insert of a gloved hand placing the cup onto walnut wood. Quiet wood tap and distant morning street hush. No dialogue.",
                "edits": [{"in": 0.0, "out": 1.5, "frames": 36}],
            },
            {
                "id": "S04",
                "title": "Sip Reaction",
                "seconds": 4,
                "prompt": "Locked medium shot at the window table. Customer takes a sip, exhales quietly, and sets the cup down. Ambient cafe room tone only, no speech.",
                "edits": [{"in": 0.0, "out": 3.5, "frames": 84}],
            },
        ],
    }


class FlowCommercialLintTests(unittest.TestCase):
    def test_clean_commercial_project_passes(self):
        wf = _clean_workflow()
        lb = _sample_look_bible()
        brief = {
            "brand_name": "RoastCo",
            "narrative_profile": "commercial_hero_30s",
            "brand_palette_hex": ["#C86A2B", "#1F1915"],
            "delivery_skus": [{"aspect_ratio": "9:16"}],
            "budget_cap_credits": 120,
        }
        tl = {
            "width": 1080,
            "total_frames": 264,
            "clips": [
                {"src": "takes/S01.mp4", "in": 0.0, "out": 2.0, "frames": 48},
                {"src": "takes/S02.mp4", "in": 0.2, "out": 4.2, "frames": 96, "subs": [[0.5, 3.5, "第一口热香，留给清晨。"]]},
                {"src": "takes/S03.mp4", "in": 0.0, "out": 1.5, "frames": 36},
                {"src": "takes/S04.mp4", "in": 0.0, "out": 3.5, "frames": 84},
            ],
            "post": {
                "subtitle_style": "douyin_safe_9x16",
                "optical_preset": "commercial_warm_lifestyle",
                "audio_profile": "commercial_web",
            },
        }
        report = lint.lint_flow_project(wf, timeline=tl, look_bible=lb, client_brief=brief)
        self.assertTrue(report["passed"], report["issues"])
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["warning_count"], 0)
        self.assertEqual(report["cinema_craft_score"], 100)

    def test_slop_and_post_only_optical_terms_blocked_unless_negated(self):
        wf = _clean_workflow()
        wf["shots"][0]["prompt"] = (
            "Epic masterpiece 8K photorealistic shot with cinematic lighting, moody shadows, "
            "heavy film grain, lens flare, vignette, and deep pores. Ambient room tone only."
        )
        wf["shots"][1]["prompt"] = (
            "Locked shot. Natural skin texture, no film grain, no lens flare, no vignette. Quiet room tone."
        )
        report = lint.lint_flow_project(wf, look_bible=_sample_look_bible())
        codes_s01 = {i["code"] for i in report["issues"] if i["target_id"] == "S01"}
        codes_s02 = {i["code"] for i in report["issues"] if i["target_id"] == "S02"}
        self.assertIn("FLOW_SLOP_BUZZWORD", codes_s01)
        self.assertIn("FLOW_POST_ONLY_OPTICAL_IN_PROMPT", codes_s01)
        self.assertNotIn("FLOW_POST_ONLY_OPTICAL_IN_PROMPT", codes_s02)
        self.assertFalse(report["passed"])

    def test_camera_physics_consecutive_push_in_and_multi_axis(self):
        wf = _clean_workflow()
        for i in range(3):
            wf["shots"][i]["prompt"] = f"Slow dolly-in close-up #{i+1}. Quiet room tone only."
        wf["shots"][3]["prompt"] = "Orbit around the table while slow dolly-in and tilt up. Quiet room tone."
        report = lint.lint_flow_project(wf, look_bible=_sample_look_bible())
        codes = {i["code"] for i in report["issues"]}
        self.assertIn("FLOW_CONSECUTIVE_PUSH_IN", codes)
        self.assertIn("FLOW_MULTI_AXIS_CAMERA", codes)
        self.assertFalse(report["passed"])

    def test_uniform_duration_and_low_breathing_shots_flagged(self):
        wf = _clean_workflow()
        wf["shots"] = [
            {
                "id": f"S{i:02d}",
                "title": f"Talk {i}",
                "seconds": 4,
                "prompt": f"Locked shot. Actor says: \"第{i}句台词。\" Ambient room tone.",
                "edits": [{"in": 0.0, "out": 3.0, "frames": 72, "subs": [[0.2, 2.5, f"第{i}句台词。"]]}],
            }
            for i in range(1, 7)
        ]
        wf["total_frames"] = 432
        report = lint.lint_flow_project(wf, look_bible=_sample_look_bible(), profile="commercial_hero_30s")
        codes = {i["code"] for i in report["issues"]}
        self.assertIn("FLOW_UNIFORM_DURATION", codes)
        self.assertIn("FLOW_LOW_BREATHING_SHOTS", codes)
        self.assertFalse(report["passed"])

    def test_native_audio_and_text_hygiene_warnings(self):
        wf = _clean_workflow()
        wf["style"] = "Vertical 9:16 live-action."
        wf["shots"][0]["prompt"] = "Locked tabletop close-up of a coffee cup steaming on walnut wood."
        wf["shots"][1]["prompt"] = "Locked shot. No cuts, lettering, captions or logos. No speech or music. Soft wind."
        report = lint.lint_flow_project(wf, look_bible=_sample_look_bible())
        codes_s01 = {i["code"] for i in report["issues"] if i["target_id"] == "S01"}
        codes_s02 = {i["code"] for i in report["issues"] if i["target_id"] == "S02"}
        self.assertIn("FLOW_NO_BGM_GUARD_MISSING", codes_s01)
        self.assertIn("FLOW_NO_TEXT_GUARD_MISSING", codes_s01)
        self.assertIn("FLOW_AUDIO_SPEC_MISSING", codes_s01)
        self.assertNotIn("FLOW_NO_BGM_GUARD_MISSING", codes_s02)
        self.assertNotIn("FLOW_NO_TEXT_GUARD_MISSING", codes_s02)

    def test_subtitle_overlap_cps_and_9x16_safe_zone_violations(self):
        wf = _clean_workflow()
        tl = {
            "width": 720,
            "total_frames": 264,
            "clips": [
                {
                    "src": "takes/S01.mp4",
                    "in": 0.0,
                    "out": 2.0,
                    "frames": 48,
                    "subs": [
                        [0.1, 0.5, "这是一句在半秒内根本读不完的超级长商业台词字幕"],
                        [0.4, 1.2, "重叠的字幕"],
                    ],
                },
                {"src": "takes/S02.mp4", "in": 0.2, "out": 4.2, "frames": 96},
                {"src": "takes/S03.mp4", "in": 0.0, "out": 1.5, "frames": 36},
                {"src": "takes/S04.mp4", "in": 0.0, "out": 3.5, "frames": 84},
            ],
            "post": {
                "subtitle_style": "legacy",
                "subtitle_margin_v": 208,
                "subtitle_play_res_y": 1440,
            },
        }
        report = lint.lint_flow_project(wf, timeline=tl, look_bible=_sample_look_bible(), profile="commercial_hero_30s")
        codes = {i["code"] for i in report["issues"]}
        self.assertIn("FLOW_SUB_OVERLAP", codes)
        self.assertIn("FLOW_SUB_CPS_EXCEEDED", codes)
        self.assertIn("FLOW_SUB_LINE_TOO_LONG", codes)
        self.assertIn("FLOW_SAFE_ZONE_BOTTOM_VIOLATION", codes)
        self.assertFalse(report["passed"])

    def test_budget_cap_and_ingredients_limit_and_unsharp_ban(self):
        wf = _clean_workflow()
        wf["budget_cap_credits"] = 40
        wf["shots"][0]["ingredient_refs"] = ["a.png", "b.png", "c.png", "d.png"]
        lb = _sample_look_bible()
        lb["post_display_prep"]["allow_unsharp_mask"] = True
        lb["brand_color_lock"] = ["not-a-hex"]
        report = lint.lint_flow_project(wf, look_bible=lb)
        codes = {i["code"] for i in report["issues"]}
        self.assertIn("FLOW_BUDGET_CAP_EXCEEDED", codes)
        self.assertIn("FLOW_INGREDIENTS_OVER_LIMIT", codes)
        self.assertIn("FLOW_UNSHARP_FORBIDDEN", codes)
        self.assertIn("FLOW_BRAND_HEX_INVALID", codes)
        self.assertFalse(report["passed"])

    def test_compile_flow_prompt_strips_post_only_optics_and_passes_lint(self):
        lb = _sample_look_bible()
        shot = {
            "id": "S01",
            "title": "Hero Cup",
            "seconds": 4,
            "focal_mm": 85,
            "prompt": "Locked close-up on the ceramic cup as steam rises. Quiet ceramic pour and morning room tone. No speech.",
            "edits": [{"in": 0.0, "out": 2.0, "frames": 48}],
        }
        compiled = lint.compile_flow_prompt(shot, lb, suppress_bgm=True, suppress_text=True)
        self.assertIn("85mm vintage spherical prime", compiled)
        self.assertIn("key-to-fill 4:1", compiled)
        self.assertIn("warm matte ceramic", compiled)
        self.assertIn("No background music or score.", compiled)
        self.assertIn("No on-screen text, captions, subtitles, or watermarks.", compiled)
        self.assertNotIn("film grain", compiled.casefold())
        self.assertNotIn("halation", compiled.casefold())

        wf = {
            "name": "Compiled Check",
            "model": "Veo 3.1",
            "aspect_ratio": "9:16",
            "fps": 24,
            "width": 1080,
            "total_frames": 48,
            "shots": [{**shot, "prompt": compiled}],
        }
        report = lint.lint_flow_project(wf, look_bible=lb)
        self.assertTrue(report["passed"], report["issues"])
        self.assertEqual(report["error_count"], 0)

    def test_cli_accepts_plan_json_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = {
                "workflow_hash": "abc",
                "name": "Plan Fixture",
                "jobs": {
                    "S01": {
                        "id": "S01",
                        "title": "Opening",
                        "seconds": 4,
                        "ratio": "9:16",
                        "model": "Omni 1.2 Flash",
                        "prompt": "Locked shot of dawn light on stone steps. Soft wind and footsteps. No speech, no music, no text.",
                        "edits": [{"in": 0, "out": 2, "frames": 48}],
                    }
                },
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            lb_path = root / "look_bible.json"
            lb_path.write_text(json.dumps(_sample_look_bible(), ensure_ascii=False), encoding="utf-8")
            j_out = root / "report.json"
            m_out = root / "report.md"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lint.main([
                    "--workflow", str(plan_path),
                    "--look-bible", str(lb_path),
                    "--json-out", str(j_out),
                    "--md-out", str(m_out),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(j_out.is_file())
            self.assertTrue(m_out.is_file())
            saved = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertTrue(saved["passed"])
            self.assertIn("Google Flow Commercial Cinema Lint", m_out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
