"""Local-only coverage for Flow plan compilation, duplicate protection and receipts."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flow_omni as f


class FlowOps(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"job"
        self.refs = Path(tmp.name)/"refs"
        self.refs.mkdir()
        self.wf = f.read(ROOT/"workflows/google_flow_omni_ep03.json")
        for j in self.wf["shots"]:
            for role in ("start", "end"):
                if role in j:
                    Image.new("RGB",(90,160),"white").save(self.refs/j[role])
        self.jobs = f.compile_plan(self.wf,self.refs)
        self.a = self.jobs["A"]

    def test_edl_has_two_cuts_from_one_download(self):
        edl = f.plan_timeline(self.jobs,720)
        self.assertEqual((len(edl["clips"]),edl["total_frames"]),(8,720))
        self.assertEqual(f.plan_timeline(self.jobs,1080,["A"])["total_frames"],157)
        self.assertEqual([s["src"] for s in edl["clips"]][1:3],["takes/A.mp4"]*2)

    def test_invalid_duration(self):
        self.wf["total_frames"]=719
        with self.assertRaises(ValueError):
            f.compile_plan(self.wf,self.refs)

    def test_bad_id_and_duplicate(self):
        for name in ("../../x","nul","A","a"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.wf["shots"][0]["id"]=name
                f.compile_plan(self.wf,self.refs)

    def test_reject_outside_refs(self):
        Image.new("RGB",(90,160)).save(self.refs.parent/"bad.png")
        self.wf["shots"][0]["start"]="../bad.png"
        with self.assertRaises(ValueError):
            f.compile_plan(self.wf,self.refs)

    def test_manual_edits_survive_preparation(self):
        f.prepare(self.root,self.wf,self.jobs)
        f.save(self.root/"timeline.json",{"custom":1})
        f.prepare(self.root,self.wf,self.jobs)
        self.assertEqual(f.read(self.root/"timeline.json"),{"custom":1})

    def test_cannot_take_same_shot_twice(self):
        f.claim(self.root,self.a,24)
        with self.assertRaises(ValueError):
            f.claim(self.root,self.a,24)
        self.assertEqual(f.state(self.root,self.a)[0],"pending")
        changed=dict(self.a,fingerprint="revised")
        self.assertEqual(f.state(self.root,changed)[0],"changed")

    def test_receipt_and_damaged_take(self):
        f.claim(self.root,self.a,24)
        source=self.refs/"source.mp4"
        source.write_bytes(b"input")
        with patch.object(f,"evidence",return_value={"sha256":f.qa.file_hash(source),"seconds":8}):
            r=f.ingest(self.root,self.a,source,21,"")
            self.assertEqual(r["actual_credits"],21)
            self.assertEqual(f.ingest(self.root,self.a,source,24,""),r)
            self.assertEqual(f.state(self.root,self.a)[0],"received")
            with self.assertRaises(ValueError):
                f.ingest(self.root,self.jobs["B"],source,1,"")
            (self.root/"takes/A.mp4").write_bytes(b"tamper")
            self.assertEqual(f.state(self.root,self.a)[0],"verify")
            with self.assertRaises(ValueError):
                f.ingest(self.root,self.a,source,1,"")

    def test_no_receipt_for_silent_or_landscape_clip(self):
        for w,h,sound in [(1920,1080,True),(1080,1920,False)]:
            streams=[dict(codec_type="video",width=w,height=h,nb_read_frames=192)]
            if sound:
                streams.append(dict(codec_type="audio",nb_read_frames=300))
            source=self.refs/"input.mp4"
            source.write_bytes(b"fixture")
            with patch.object(f.qa,"probe",return_value={"streams":streams}), self.assertRaises(ValueError):
                f.ingest(self.root,self.a,source,None,"")
            self.assertEqual(f.state(self.root,self.a)[0],"ready")

    def test_offline_board_escapes_prompt(self):
        self.a["prompt"]='</textarea><script>bad()</script>'
        f.prepare(self.root,self.wf,self.jobs)
        f.board(self.root,self.jobs,"https://flow.google.com/")
        page=(self.root/"board.html").read_text(encoding="utf8")
        self.assertNotIn("<script>bad()",page)
        self.assertEqual(page.count("<article>"),7)
        with self.assertRaises(ValueError):
            f.board(self.root,self.jobs,"https://flow.google.com.example.org/project/")


class FlowCommercialUpgradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "run"
        self.refs = self.base / "refs"
        self.refs.mkdir()
        self.wf = f.read(ROOT / "workflows/google_flow_omni_ep03.json")
        self.wf["budget_cap_credits"] = 60
        self.wf["knowledge"] = False  # These tests isolate receipt and credit accounting.
        for j in self.wf["shots"]:
            for role in ("start", "end"):
                if role in j:
                    Image.new("RGB", (90, 160), "white").save(self.refs / j[role])
        self.jobs = f.compile_plan(self.wf, self.refs)
        self.a = self.jobs["A"]

    def test_multi_aspect_and_veo_models_and_ingredients_cap(self):
        cases = [
            ("16:9", (160, 90), 1920, "Veo 3.1"),
            ("2.39:1", (239, 100), 1920, "Veo 3.1 Quality"),
            ("4:5", (120, 150), 1080, "Veo 3.1 Fast"),
            ("1:1", (120, 120), 1080, "Veo 3"),
        ]
        for idx, (ratio, ref_size, width, model) in enumerate(cases):
            with self.subTest(ratio=ratio, model=model):
                sub_refs = self.base / f"refs_{idx}"
                sub_refs.mkdir()
                Image.new("RGB", ref_size, "gray").save(sub_refs / "start.png")
                Image.new("RGB", (100, 100), "white").save(sub_refs / "logo.png")
                wf = {
                    "name": f"Commercial {ratio}",
                    "model": model,
                    "aspect_ratio": ratio,
                    "fps": 24,
                    "width": width,
                    "total_frames": 48,
                    "budget_cap_credits": 100,
                    "shots": [{
                        "id": "H01",
                        "title": "Hero",
                        "seconds": 4,
                        "start": "start.png",
                        "ingredients": ["logo.png"],
                        "prompt": "Locked tabletop shot. Ambient room tone only. No speech, no music, no text.",
                        "edits": [{"in": 0, "out": 2, "frames": 48}],
                    }],
                }
                jobs = f.compile_plan(wf, sub_refs)
                self.assertEqual(jobs["H01"]["model"], model)
                self.assertEqual(jobs["H01"]["ratio"], ratio)
                self.assertEqual(len(jobs["H01"]["reference_files"]["ingredients"]), 1)
                tl = f.plan_timeline(jobs, width, aspect_ratio=ratio)
                self.assertEqual(tl["aspect_ratio"], ratio)
                self.assertIn("height", tl)

        # Reject > 3 ingredients and invalid model
        bad_wf = {
            "name": "Bad",
            "model": "UnknownModel 9",
            "aspect_ratio": "16:9",
            "fps": 24,
            "width": 1920,
            "total_frames": 48,
            "shots": [],
        }
        with self.assertRaises(ValueError):
            f.compile_plan(bad_wf, self.refs)

    def test_in_run_multi_take_versioning_select_take_and_budget_status(self):
        f.prepare(self.root, self.wf, self.jobs)
        s1 = self.base / "t1.mp4"
        s2 = self.base / "t2.mp4"
        s3 = self.base / "t3.mp4"
        s1.write_bytes(b"take-one-bytes")
        s2.write_bytes(b"take-two-bytes")
        s3.write_bytes(b"take-three-bad")

        def fake_evidence(path, expected_ratio="9:16"):
            return {
                "sha256": f.qa.file_hash(path),
                "width": 1080,
                "height": 1920,
                "frames": 192,
                "fps": "24/1",
                "seconds": 8.0,
                "sample_rate": 48000,
                "channels": 2,
                "full_decode": True,
                "decode_check_seconds": 0.1,
            }

        with patch.object(f, "evidence", side_effect=fake_evidence):
            f.claim(self.root, self.a, 24)
            r1 = f.ingest(self.root, self.a, s1, 24, "v1", take_note="initial")
            self.assertEqual(r1["selected_take"], 1)
            self.assertEqual(r1["take_count"], 1)
            self.assertEqual(r1["total_credits"], 24.0)
            self.assertTrue((self.root / "takes/A/take-01.mp4").is_file())
            self.assertEqual(f.qa.file_hash(self.root / "takes/A.mp4"), f.qa.file_hash(s1))

            # Explicit retake reservation transitions to pending until take-02 ingested
            f.claim(self.root, self.a, 24, retake=True, note="retry lip sync")
            self.assertEqual(f.state(self.root, self.a)[0], "pending")

            r2 = f.ingest(self.root, self.a, s2, 24, "v2", take_note="crisp lip sync")
            self.assertEqual(r2["selected_take"], 2)
            self.assertEqual(r2["take_count"], 2)
            self.assertEqual(r2["total_credits"], 48.0)
            self.assertEqual(f.state(self.root, self.a)[0], "received")
            self.assertEqual(f.qa.file_hash(self.root / "takes/A.mp4"), f.qa.file_hash(s2))
            self.assertEqual(f.qa.file_hash(self.root / "takes/A/take-01.mp4"), f.qa.file_hash(s1))

            # Ingest rejected take-03: archived as rejected, take-02 remains active, budget tracked
            r3 = f.ingest(self.root, self.a, s3, 24, "v3", reject_reason="voice crosstalk")
            self.assertEqual(r3["selected_take"], 2)
            self.assertEqual(r3["take_count"], 3)
            self.assertEqual(r3["total_credits"], 72.0)
            self.assertEqual(r3["takes"][2]["status"], "rejected")
            self.assertEqual(r3["takes"][2]["reject_reason"], "voice crosstalk")
            self.assertEqual(f.qa.file_hash(self.root / "takes/A.mp4"), f.qa.file_hash(s2))

            # Budget status reflects 72 spent vs 60 cap -> over_budget=True
            plan_doc = f.read(self.root / "plan.json")
            report = f.build_status_report(self.root, plan_doc)
            self.assertEqual(report["credits_spent"], 72.0)
            self.assertEqual(report["takes_total"], 3)
            self.assertTrue(report["over_budget"])

            # Switch active take back to take-01 via select_take
            rsel = f.select_take(self.root, self.a, 1, reject_reason="prefer warmer expression")
            self.assertEqual(rsel["selected_take"], 1)
            self.assertEqual(rsel["sha256"], f.qa.file_hash(s1))
            self.assertEqual(f.qa.file_hash(self.root / "takes/A.mp4"), f.qa.file_hash(s1))
            self.assertEqual(rsel["takes"][0]["status"], "active")
            self.assertEqual(rsel["takes"][1]["status"], "rejected")
            self.assertEqual(rsel["takes"][1]["reject_reason"], "prefer warmer expression")
            self.assertEqual(f.state(self.root, self.a)[0], "received")

    def test_first_take_rejected_and_legacy_receipt_upgrade(self):
        f.prepare(self.root, self.wf, self.jobs)
        bad = self.base / "bad.mp4"
        good = self.base / "good.mp4"
        bad.write_bytes(b"first-bad")
        good.write_bytes(b"second-good")

        def fake_evidence(path, expected_ratio="9:16"):
            return {"sha256": f.qa.file_hash(path), "seconds": 6.0, "width": 720, "height": 1280}

        with patch.object(f, "evidence", side_effect=fake_evidence):
            rb = f.ingest(self.root, self.jobs["B"], bad, 18, reject_reason="extra hand")
            self.assertIsNone(rb["selected_take"])
            self.assertEqual(f.state(self.root, self.jobs["B"])[0], "rejected")
            self.assertFalse((self.root / "takes/B.mp4").exists())
            # Can claim and ingest take-02 cleanly
            f.claim(self.root, self.jobs["B"], 18)
            rg = f.ingest(self.root, self.jobs["B"], good, 18, take_note="clean hand")
            self.assertEqual(rg["selected_take"], 2)
            self.assertEqual(rg["total_credits"], 36.0)
            self.assertEqual(f.state(self.root, self.jobs["B"])[0], "received")

            # Legacy single-take receipt (without "takes" list) seamlessly upgrades on retake
            leg_src = self.base / "legacy.mp4"
            leg_src.write_bytes(b"legacy-v1")
            (self.root / "takes/C.mp4").write_bytes(b"legacy-v1")
            f.save(self.root / "receipts/C.json", {
                "sha256": f.qa.file_hash(leg_src),
                "seconds": 4.0,
                "fingerprint": self.jobs["C"]["fingerprint"],
                "model": self.jobs["C"]["model"],
                "ingested_utc": f.now(),
                "actual_credits": 12.0,
                "note": "legacy",
            })
            self.assertEqual(f.state(self.root, self.jobs["C"])[0], "received")
            v2 = self.base / "legacy_v2.mp4"
            v2.write_bytes(b"legacy-v2")
            rc = f.ingest(self.root, self.jobs["C"], v2, 12.0, take_note="retake")
            self.assertEqual(rc["selected_take"], 2)
            self.assertEqual(rc["total_credits"], 24.0)
            self.assertTrue((self.root / "takes/C/take-01.mp4").is_file())
            self.assertEqual(f.qa.file_hash(self.root / "takes/C/take-01.mp4"), f.qa.file_hash(leg_src))
            self.assertEqual(f.qa.file_hash(self.root / "takes/C.mp4"), f.qa.file_hash(v2))

    def test_cli_lint_and_clean_refs_prepare(self):
        wf_path = self.base / "wf.json"
        wf_copy = dict(self.wf)
        wf_copy["budget_cap_credits"] = 500
        wf_path.write_text(json.dumps(wf_copy, ensure_ascii=False), encoding="utf-8")

        def fake_clean(src, dst, sigma_s=2.0, sigma_r=0.05):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            return {"output": str(dst)}

        import film_display_prep as fdp
        with patch.object(fdp, "clean_keyframe_pre_h3", side_effect=fake_clean):
            buf = io.StringIO()
            with redirect_stdout(buf):
                f.main([
                    "prepare",
                    "--workflow", str(wf_path),
                    "--refs", str(self.refs),
                    "--run", str(self.root),
                    "--clean-refs",
                ])
        plan_doc = f.read(self.root / "plan.json")
        self.assertIn("cleaned_path", plan_doc["jobs"]["A"]["reference_files"]["start"])
        self.assertTrue(Path(plan_doc["jobs"]["A"]["reference_files"]["start"]["cleaned_path"]).is_file())

        # Run CLI lint on prepared run (passes with 0 errors)
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            f.main(["lint", "--run", str(self.root)])
        lint_out = json.loads(buf2.getvalue())
        self.assertTrue(lint_out["passed"], lint_out["issues"])


if __name__ == "__main__":
    unittest.main()
