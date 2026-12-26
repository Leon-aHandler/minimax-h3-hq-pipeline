"""Offline hook review tests. Only synthetic plans and the read-only baseline sample are used."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hook_review as hr
from film_kb import KnowledgeBase
from gpu_guard import OutputReceipt

SAMPLE = ROOT / "samples" / "pass2-latent-refine-native-av.mp4"


class HookReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.home = self.base / "isolated"
        env = patch.dict(os.environ, {"FILM_KB_HOME": str(self.home)})
        env.start()
        self.addCleanup(env.stop)
        self.cue = dict(start=.3, end=1.8, ref="DH-DETAIL", channel="audio", direction="听清细节")
        self.hooks = dict(version=1, enabled=True, cues=[self.cue])
        self.graph = {"5": {"inputs": {"prompt": "听清细节"}}}
        self.h3 = dict(knowledge_review=dict(engine="h3", hooks=self.hooks))
        self.flow = dict(jobs={"S01": dict(fingerprint="v1", knowledge_review=dict(engine="flow", hooks=self.hooks))})

    def put(self, rel, data):
        path = self.base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        return path

    def test_read_only_default_unverified_pair_cannot_claim_approval(self):
        plan = self.put("preflight.json", self.h3)
        with redirect_stdout(StringIO()) as report:
            hr.main(["--plan", str(plan), "--media", str(SAMPLE)])
        data = json.loads(report.getvalue())
        self.assertIsNone(data["path"])
        self.assertFalse(self.home.exists())
        card = data["card"]
        self.assertEqual((card["level"], card["status"]), ("K0", "draft"))
        self.assertEqual(card["film"]["media"]["frames"], 124)
        self.assertEqual(card["film"]["media"]["audio"], "aac")
        self.assertIn(hr.qa.file_hash(SAMPLE), card["evidence"][1])
        self.assertFalse(card["film"]["receipt_matched"])
        self.assertEqual(hr.review(plan, SAMPLE, rating="good", note="样例", at=1)["level"], "K0")

    def test_technical_cli_file_is_searchable_without_becoming_a_creative_reference(self):
        plan = self.put("dry-run.json", dict(dry_run=True, preflight=self.h3))
        with redirect_stdout(StringIO()) as report:
            hr.main(["--plan", str(plan), "--media", str(SAMPLE), "--save"])
        doc = json.loads(report.getvalue())
        self.assertTrue(Path(doc["path"]).is_relative_to(self.home / "cards"))
        db = KnowledgeBase(library=self.home, catalog=self.home / "empty", home=self.home, mode="lexical")
        card = db.get(doc["card"]["id"])
        self.assertEqual(card["level"], "K0")
        self.assertTrue(db.search(card["id"], purpose="create")["abstained"])
        self.assertEqual(card["film"]["rating"], "pending")
        self.assertNotIn(str(self.base), json.dumps(card, ensure_ascii=False))

    def test_only_manual_verdict_plus_receipt_can_form_a_creative_reference(self):
        plan = self.put("h3/preflight.json", self.h3)
        from h3_checkpoint import digest
        self.put("h3/workflow-api.json", self.graph)
        self.put("h3/result.json", dict(sha256=hr.qa.file_hash(SAMPLE), workflow_sha256=digest(self.graph)))
        card = hr.review(plan, SAMPLE, rating="good", at=.8, note="测试观察")
        self.assertEqual((card["level"], card["status"]), ("K2", "active"))
        self.assertEqual(card["film"]["cues"][0]["direction"], "听清细节")
        self.assertEqual(card["film"]["observed_refs"], ["DH-DETAIL"])
        self.assertEqual(hr.review(plan, SAMPLE, rating="good", at=3, note="窗外观察")["level"], "K0")
        path = hr.save(card)
        self.assertTrue(path.is_relative_to(self.home / "cards"))
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            hr.save(card)
        self.assertEqual(before, path.read_bytes())
        db = KnowledgeBase(library=self.home, catalog=self.home / "empty", home=self.home, mode="lexical")
        result = db.search(card["id"], purpose="create")
        self.assertEqual(result["hits"][0]["id"], card["id"])
        self.assertEqual(result["hits"][0]["film"]["at"], .8)
        fail = hr.review(plan, SAMPLE, rating="bad", at=.9, note="测试异常")
        hr.save(fail)
        self.assertEqual(db.get(fail["id"])["status"], "failed")
        self.assertTrue(db.search(fail["id"], purpose="create")["abstained"])
        self.assertEqual(db.search(fail["id"], purpose="diagnose")["hits"][0]["id"], fail["id"])

    def test_h3_unverified_legacy_and_receipt_only_accepts_final_pass(self):
        plan = self.put("h3/preflight.json", self.h3)
        self.put("h3/result.json", dict(sha256=hr.qa.file_hash(SAMPLE)))
        self.assertEqual(hr.review(plan, SAMPLE, rating="good", at=.8, note="测试")["level"], "K0")
        self.put("h3/result.json", {})
        self.put("h3/workflow-api.json", self.graph)
        exports = {"14": {"copy": str(self.base / "pass1.mp4")}, "28": {"copy": str(SAMPLE)}}
        self.put("h3/exports.json", exports)
        receipt = OutputReceipt(self.base, [self.base / "pass1.mp4", SAMPLE], {})
        record = dict(result=exports, files=["0" * 64, hr.qa.file_hash(SAMPLE)], knowledge={"prompt": "听清细节"})
        self.put(receipt.path, record)
        self.assertTrue(hr.review(plan, SAMPLE)["film"]["receipt_matched"])
        self.put(receipt.path, dict(record, files=record["files"][::-1]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            hr.review(plan, SAMPLE)
        self.put(receipt.path, dict(record, knowledge={"prompt": "旧提示词"}))
        with self.assertRaisesRegex(ValueError, "提示词"):
            hr.review(plan, SAMPLE)

    def test_flow_receipt_needs_current_verified_take(self):
        from flow_omni import digest
        spec = dict(model="Omni 1.2 Flash", ratio="16:9", seconds=5, outputs=1, prompt="听清细节")
        fingerprint = digest([spec, {}])
        self.flow["jobs"]["S01"].update(**spec, id="S01", fingerprint=fingerprint, reference_files={})
        plan = self.put("flow/plan.json", self.flow)
        for shot in (None, "S02", "../S01"):
            with self.assertRaises(ValueError):
                hr.review(plan, SAMPLE, shot=shot)
        dest = self.base / "flow/takes/S01.mp4"
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(SAMPLE.read_bytes())
        sha = hr.qa.file_hash(SAMPLE)
        rec = dict(fingerprint=fingerprint, sha256=sha, selected_take=1,
                   takes=[dict(sha256=sha, status="active", take_number=1)])
        for change in (dict(fingerprint="other"), dict(selected_take=None), dict(sha256="0"*64),
                       dict(selected_take=2), dict(takes=[dict(sha256=sha, status="rejected", take_number=1)])):
            self.put("flow/receipts/S01.json", dict(rec, **change))
            with self.assertRaises(ValueError):
                hr.review(plan, SAMPLE, shot="S01")
        self.put("flow/receipts/S01.json", rec)
        self.assertTrue(hr.review(plan, SAMPLE, shot="S01")["film"]["receipt_matched"])
        self.flow["jobs"]["S01"]["prompt"] = "不同的任务"
        with self.assertRaisesRegex(ValueError, "指纹"):
            hr.review(self.put("flow/plan.json", self.flow), SAMPLE, shot="S01")

    def test_variant_cannot_borrow_primary_report(self):
        cue = dict(clip_index=0, kind="hold", start=.5, end=1.5, ref="DH-ENDING")
        self.put("Film.edit_ir.json", dict(total_frames=124))
        self.put("delivery.json", dict(master_sha256="0"*64, drama_hooks="QC/drama-hooks.json",
                                        edit_ir="Film.edit_ir.json",
                                        variants={"sibling": dict(master_sha256=hr.qa.file_hash(SAMPLE))}))
        plan = self.put("QC/drama-hooks.json", dict(self.hooks, cues=[cue], results=[]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            hr.review(plan, SAMPLE)

    def test_overlap_and_audio_lead_use_distinct_windows(self):
        ir = dict(fps=24, clips=[
            dict(id="TITLE_CARD", timeline_duration_frames=24, timeline_in_frames=0, transition_in={}),
            dict(id="prev", timeline_duration_frames=46, timeline_in_frames=24, transition_in={}),
            dict(id="next", timeline_duration_frames=45, timeline_in_frames=70,
                 transition_in=dict(type="dissolve", frames=5)),
        ])
        row = dict(clip_index=1, clip_id="next", clip_offset_s=67/24, start=0, end=2,
                   timeline_start_s=67/24, timeline_end_s=115/24, kind="hold")
        hooks = dict(fps=24, title_frames=24)
        hr.check_clip(row, ir, hooks)
        with self.assertRaisesRegex(ValueError, "时间窗"):
            hr.check_clip(dict(row, end=3), ir, hooks)
        ir["clips"][2]["transition_in"] = dict(type="cut")
        lead = dict(row, clip_offset_s=70/24, timeline_start_s=66/24, timeline_end_s=70/24,
                    start=0., end=.2, kind="lead", lead_frames=4)
        hr.check_clip(lead, ir, hooks)
        with self.assertRaisesRegex(ValueError, "时间窗"):
            hr.check_clip(dict(lead, lead_frames=5), ir, hooks)

    def test_post_validation_uses_master_time_and_preserves_skips(self):
        cue = dict(clip_index=1, kind="dip", start=0., end=.8, ref="DH-MUSIC-DIP")
        self.put("delivery.json", dict(master_sha256=hr.qa.file_hash(SAMPLE), drama_hooks="QC/drama-hooks.json",
                                       edit_ir="Film.edit_ir.json"))
        self.put("Film.edit_ir.json", dict(fps=24, total_frames=124, clips=[
            dict(id="A", timeline_in_frames=0, timeline_duration_frames=72, transition_in={}),
            dict(id="B", timeline_in_frames=72, timeline_duration_frames=52, transition_in={}),
        ]))
        after = dict(cue, clip_id="B", clip_offset_s=3., status="applied", timeline_start_s=3., timeline_end_s=3.8)
        raw = dict(self.hooks, fps=24, cues=[cue], results=[after])
        out = self.put("QC/drama-hooks.json", raw)
        card = hr.review(out, SAMPLE)
        self.assertEqual(card["film"]["cues"][0]["start"], 3.)
        self.assertEqual(card["stage"], "post")
        self.assertTrue(card["film"]["receipt_matched"])
        after["ref"] = "DH-MUSIC-RETURN"
        with self.assertRaisesRegex(ValueError, "结果与计划不符"):
            hr.review(self.put("QC/drama-hooks.json", raw), SAMPLE)
        after["ref"] = cue["ref"]
        after["timeline_end_s"] = 4.8
        with self.assertRaisesRegex(ValueError, "时间窗"):
            hr.review(self.put("QC/drama-hooks.json", raw), SAMPLE)
        raw["results"] = [dict(cue, status="skipped", reason="music absent")]
        skipped = hr.review(self.put("QC/drama-hooks.json", raw), SAMPLE, rating="good", at=.4, note="测试")
        self.assertEqual(skipped["level"], "K0")
        self.assertEqual(skipped["film"]["cues"][0]["status"], "skipped")

    def test_probe_rejects_invalid_media_and_ranges(self):
        plan = self.put("preflight.json", self.h3)
        broken = self.put("wrong.mp4", {"duration": 6, "video": "fake"})
        with self.assertRaises((RuntimeError, ValueError)):
            hr.review(plan, broken)
        for kwargs in (dict(rating="good"), dict(rating="bad", at=.5), dict(at=60), dict(at=float("nan"))):
            with self.assertRaises(ValueError):
                hr.review(plan, SAMPLE, **kwargs)
        with self.assertRaisesRegex(ValueError, "音轨"):
            hr.windows(self.hooks, dict(seconds=5, audio=None), False)
        for value in (-.5, 0, float("nan"), float("inf"), True, 7):
            self.cue["end"] = value
            with self.assertRaisesRegex(ValueError, "时间窗"):
                hr.windows(self.hooks, dict(seconds=5), False)
        self.assertFalse(self.home.exists())


if __name__ == "__main__":
    unittest.main()
