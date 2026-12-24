"""Offline checks for native Flow requests, local evidence and replay boundaries."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flow_omni as flow


class FlowKnowledgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run_dir = self.base / "run"
        self.wf = flow.read(ROOT / "examples/dialogue-flow.json")
        self.cli = ["prepare", "--workflow", str(self.base / "flow.json"), "--refs", str(self.base),
                    "--run", str(self.run_dir), "--json"]

    @staticmethod
    def creation(adviser, request, job):
        return job["prompt"] + " Hold the reaction.", {
            "applied": [{"stage": "acting", "direction": "Hold the reaction.", "ref": "act.reaction"}],
            "checks": [{"code": "CHECK_TIMING", "status": "warn", "message": "核对时间"}],
            "items": [{"query": "仅供本地检索", "evidence": []}],
        }

    def prepare(self, *flags):
        flow.save(self.base / "flow.json", self.wf)
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            flow.main([*self.cli, *flags])
        json.loads(out.getvalue())
        return err.getvalue()

    def test_default_applies_before_hash_and_excludes_local_review(self):
        self.wf["compile_with_look_bible"] = True
        look = {"optical_profile": {"lens_family": "spherical", "focal_lengths_mm": [50]}}
        before = deepcopy(self.wf)
        with patch.object(flow.kb_workflow, "flow_create", side_effect=self.creation) as create:
            jobs = flow.compile_plan(self.wf, self.base, look_bible=look)
            self.assertIs(create.call_args.args[1], True)
            legacy = flow.compile_plan(self.wf, self.base, look_bible=look, no_knowledge=True)["desk"]
            create.assert_called_once()
        self.assertEqual(before, self.wf)
        job = jobs["desk"]
        self.assertIn("50mm spherical", job["prompt"])
        self.assertEqual(job["prompt"], legacy["prompt"] + " Hold the reaction.")
        self.assertNotEqual(job["fingerprint"], legacy["fingerprint"])
        spec = {k: job[k] for k in ("model", "ratio", "outputs", "seconds", "prompt")}
        self.assertEqual(job["fingerprint"], flow.digest([spec, {}]))
        self.assertNotIn("knowledge", job)
        self.assertNotIn("仅供本地检索", job["prompt"])
        self.assertNotIn("仅供本地检索", json.dumps(flow.plan_timeline(jobs, 1280), ensure_ascii=False))

    def test_shot_override_and_cli_disable(self):
        self.wf["knowledge"] = False
        self.wf["shots"].append(dict(self.wf["shots"][0], id="second", knowledge=True))
        self.wf["total_frames"] *= 2
        with patch.object(flow.kb_workflow, "flow_create", side_effect=self.creation) as create:
            shots = flow.compile_plan(self.wf, self.base)
            self.assertNotIn("knowledge_review", shots["desk"])
            self.assertIn("knowledge_review", shots["second"])
            with patch.object(flow.commercial_lint, "lint_flow_project", side_effect=AssertionError):
                self.prepare("--no-knowledge")
            create.assert_called_once()
        for job in flow.read(self.run_dir / "plan.json")["jobs"].values():
            self.assertNotIn("knowledge_review", job)
            self.assertNotIn("Hold the reaction.", job["prompt"])

    def test_replay_protects_prompt_evidence_and_checks_external_inputs(self):
        self.wf.update(look_bible="look.json", compile_with_look_bible=True)
        self.wf["shots"][0]["start"] = "first.png"
        look = {"optical_profile": {"focal_lengths_mm": [50]}}
        flow.save(self.base / "look.json", look)
        Image.new("RGB", (160, 90)).save(self.base / "first.png")
        with patch.object(flow.kb_workflow, "flow_create", side_effect=self.creation):
            self.assertIn("CHECK_TIMING", self.prepare())
        plan_path = self.run_dir / "plan.json"
        prompt_path = self.run_dir / "prompts/desk.txt"
        old_plan, old_prompt = plan_path.read_bytes(), prompt_path.read_bytes()
        job = flow.read(plan_path)["jobs"]["desk"]
        flow.claim(self.run_dir, job, 6)
        with patch.object(flow.kb_workflow, "flow_create", side_effect=AssertionError), \
                patch.object(flow, "_base_shot", side_effect=AssertionError), \
                patch.object(flow.commercial_lint, "lint_flow_project", side_effect=AssertionError):
            self.prepare()
            self.assertEqual(flow.state(self.run_dir, job)[0], "pending")
            self.wf["name"] += " revised"
            with self.assertRaisesRegex(ValueError, "different plan"):
                self.prepare()
            self.wf["name"] = self.wf["name"].removesuffix(" revised")
            flow.save(self.base / "look.json", {"optical_profile": {"focal_lengths_mm": [85]}})
            with self.assertRaisesRegex(ValueError, "Look Bible changed"):
                self.prepare()
            flow.save(self.base / "look.json", look)
            Image.new("RGB", (160, 90), "white").save(self.base / "first.png")
            with self.assertRaisesRegex(ValueError, "references changed"):
                self.prepare()
        self.assertEqual(plan_path.read_bytes(), old_plan)
        self.assertEqual(prompt_path.read_bytes(), old_prompt)

    def test_existing_plan_before_default_does_not_gain_a_review(self):
        self.prepare("--no-knowledge")
        path = self.run_dir / "plan.json"
        old = path.read_bytes()
        with patch.object(flow.kb_workflow, "flow_create", side_effect=AssertionError):
            self.prepare()
        self.assertEqual(old, path.read_bytes())
        prompt = self.run_dir / "prompts/desk.txt"
        prompt.write_text("Manual revision", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Prompt file"):
            self.prepare()
        self.assertEqual(prompt.read_text(encoding="utf8"), "Manual revision")

    def test_pre_upgrade_inline_look_does_not_require_current_directing_cards(self):
        self.wf.update(look_bible={"optical_profile": {"focal_lengths_mm": [50]}}, compile_with_look_bible=True)
        self.prepare("--no-knowledge")
        path = self.run_dir / "plan.json"
        legacy = flow.read(path)
        del legacy["jobs"]["desk"]["look_bible_hash"]
        flow.save(path, legacy)
        with patch.object(flow, "_base_shot", side_effect=AssertionError), \
                patch.object(flow.kb_workflow, "flow_create", side_effect=AssertionError):
            self.prepare()
        self.assertEqual(flow.read(path), legacy)

    def test_final_prompt_and_budget_are_checked_before_reserving(self):
        self.wf["budget_cap_credits"] = 1
        self.wf["client_brief"] = {"forbidden_terms": ["Hold the reaction"]}
        with patch.object(flow.kb_workflow, "flow_create", side_effect=self.creation):
            warnings = self.prepare()
        job = flow.read(self.run_dir / "plan.json")["jobs"]["desk"]
        codes = {c["code"] for c in job["knowledge_review"]["checks"]}
        self.assertIn("FLOW_BRIEF_FORBIDDEN_TERM", codes)
        self.assertIn("FLOW_BUDGET_CAP_EXCEEDED", codes)
        self.assertNotIn("FLOW_LOOK_BIBLE_MISSING", codes)
        self.assertIn("FLOW_BRIEF_FORBIDDEN_TERM", warnings)
        self.assertNotIn("FLOW_BRIEF_FORBIDDEN_TERM", job["prompt"])
        self.assertEqual(flow.state(self.run_dir, job)[0], "ready")

    def test_only_exact_original_ep03_is_frozen(self):
        wf = flow.read(ROOT / "workflows/google_flow_omni_ep03.json")
        for shot in wf["shots"]:
            for role in ("start", "end"):
                if role in shot:
                    Image.new("RGB", (90, 160)).save(self.base / shot[role])
        with patch.object(flow.kb_workflow, "flow_create", side_effect=self.creation) as create:
            flow.compile_plan(wf, self.base)
            create.assert_not_called()
            wf["shots"][0]["prompt"] += " A revised opening."
            flow.compile_plan(wf, self.base)
            self.assertEqual(create.call_count, len(wf["shots"]))


if __name__ == "__main__":
    unittest.main()
