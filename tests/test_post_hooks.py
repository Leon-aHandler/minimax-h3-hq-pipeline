"""Isolated CPU tests for shared post hook scheduling, audio envelopes and replay."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import drama_hooks
import kb_workflow
import post_delivery
import post_hooks
import post_sources
import post_v2_rhythm
from film_kb import KnowledgeBase

SAMPLE = ROOT / "samples/pass2-latent-refine-native-av.mp4"


def clip(key):
    return dict(id=key, frames=48, src=str(SAMPLE), has_dialogue=False, source_duration_s=5,
                **{"in": .5, "out": 2.5}, origin={"sample_rate": 32000, "engine": "h3"})


def cue(kind, idx=0, a=.25, b=1.5):
    return dict(clip_index=idx, kind=kind, start=a, end=b, db=-3., ref="DH-QUIET")


def schedule(edl, *cues, v2=None):
    plan = dict(enabled=True, version=1, cues=list(cues), checks=[], evidence=[])
    with patch.object(drama_hooks, "plan_post", return_value=plan):
        return post_hooks.prepare(edl, v2)


class HookScheduling(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.edl = dict(clips=[clip("A"), clip("B")], total_frames=96, post={})

    def test_real_catalog_checks_both_paths_without_delivery(self):
        kb = KnowledgeBase(library=ROOT / "knowledge", home=self.root / "index", mode="lexical",
                           auto_refresh=False)
        tl = self.root / "in.json"
        doc = dict(width=640, aspect_ratio="16:9", clips=[
            dict(src=str(SAMPLE), engine="h3", in_frame=24, out_frame=120, subs=[[2.3, 4.9, "一句话"]])])
        tl.write_text(json.dumps(doc), "utf8")
        with patch.object(kb_workflow, "_database", return_value=kb):
            for v2 in (False, True):
                with redirect_stdout(StringIO()) as log:
                    self.assertTrue(post_delivery.deliver(tl, self.root / "out", check=True, v2=v2))
                self.assertFalse((self.root / "out").exists())
                report = json.JSONDecoder().raw_decode(log.getvalue())[0]["drama_hooks"]
                self.assertEqual(report["results"][0]["status"], "planned")
                self.assertAlmostEqual(report["results"][0]["timeline_start_s"], 1.22)
                self.assertEqual(report["results"][0]["ref"], "DH-FAIL-SPEECH")
        with patch.object(drama_hooks, "plan_post", side_effect=AssertionError("disabled retrieval")):
            for v2, field in ((False, "knowledge"), (True, "hooks")):
                tl.write_text(json.dumps(dict(doc, **{field: False})), "utf8")
                with redirect_stdout(StringIO()) as log:
                    self.assertTrue(post_delivery.deliver(tl, self.root / "out", check=True, v2=v2))
                self.assertNotIn("drama_hooks", log.getvalue())

    def test_h3_local_sidecar_whitelist_and_manual_precedence(self):
        asset = self.root / "chosen.mp4"
        asset.write_bytes(SAMPLE.read_bytes())
        sidecar = asset.with_suffix(".preflight.json")
        sidecar.write_text(json.dumps({"knowledge_review": {"hooks": {
            "role": "middle", "audio_allowed": False, "evidence": ["PRIVATE"],
            "cues": [{"ref": "DH-DETAIL", "pairing": "DH-LEAD", "start": 0, "end": .2, "direction": "PRIVATE"},
                     {"ref": "<script>PRIVATE</script>", "start": 0, "end": .2}]}}}), "utf8")
        tl = self.root / "in.json"
        doc = {"shots": [{"file": asset.name, "in": 0, "out": 48},
                         {"file": asset.name, "in": 48, "out": 96, "hooks": False}]}
        tl.write_text(json.dumps(doc), "utf8")
        edl = post_sources.prepare(tl)
        self.assertEqual(edl["clips"][0]["hooks"], {
            "role": "middle", "audio_allowed": False, "source_time": True,
            "cues": [{"ref": "DH-DETAIL", "start": 0, "end": .2}, {"ref": "DH-LEAD", "start": 0, "end": .2}],
        })
        self.assertIs(edl["clips"][1]["hooks"], False)
        self.assertNotIn("PRIVATE", json.dumps(edl))

    def test_bed_gain_does_not_stack_or_touch_other_intervals(self):
        self.edl["post"].update(title_card={"frames": 12}, bgm="provided.wav")
        self.edl["clips"][1]["transition_in"] = {"type": "dissolve", "frames": 6}
        self.edl["total_frames"] -= 6
        plan = schedule(self.edl, cue("focus", 1), cue("focus", 1), cue("dip"), cue("return", 1))
        a3 = np.full((48000 * 5, 2), .125)
        a4 = a3.copy()
        post_hooks.apply_mix(plan, a3, a4, 48000, [])
        row, dupe, dip, back = plan["results"]
        self.assertEqual(dupe["reason"], "density_guard")
        self.assertEqual(row["start_sample"], 120000)  # 0.5 s title + 2 s - 0.25 s dissolve + 0.25 s
        self.assertAlmostEqual(row["clip_offset_s"], 2.25)
        self.assertTrue(np.all(a3[:120000] == .125) and np.all(a3[180000:] == .125))
        self.assertAlmostEqual(a3[144000, 0], .125 * 10 ** (-3/20))
        for change in (row, dip, back):
            self.assertLess(change["measured_db"], 0)
            self.assertEqual(change["status"], "applied")
        self.assertLess(a4[133000, 0], a4[177000, 0])
        self.assertTrue(np.all(a4 <= .125))

    def test_no_synthesis_explicit_mix_and_silent_beds(self):
        plan = schedule(self.edl, cue("focus"), cue("dip"))
        blank = np.zeros((48000 * 4, 2))
        post_hooks.apply_mix(plan, blank, blank, 48000, [])
        self.assertEqual([row["reason"] for row in plan["results"]], ["silent_bed", "no_music_track"])
        self.assertFalse(blank.any())
        self.edl["post"]["audio_vacuum"] = [{"affect": ["roomtone"], "start_s": .4, "end_s": 1}]
        self.assertEqual(schedule(self.edl, cue("focus"))["results"][0]["reason"], "explicit_automation")
        self.assertEqual(schedule(self.edl, cue("focus"), v2={"audio": False})["results"][0]["reason"],
                         "audio_disabled")
        self.edl["clips"][0]["hooks"] = {"audio": False}
        self.assertEqual(schedule(self.edl, cue("focus"))["results"][0]["reason"], "audio_disabled")

    def test_lead_requires_verified_nonspeech_source_handles(self):
        lead = cue("lead", 1, 0, .2)
        report = schedule(self.edl, lead)
        row = report["results"][0]
        self.assertEqual(row["lead_frames"], 4)
        self.assertAlmostEqual(row["timeline_start_s"], 2 - 4/24)
        probes = [dict(has_subs=False, muted=False, has_dialogue=False,
                       l_cut_s=0., j_cut_s=0., speed=1., in_s=.5) for _ in range(2)]
        blocked = deepcopy(report)
        probes[1]["has_subs"] = True  # New ASR evidence overrides the initial shot plan.
        post_hooks.set_leads(blocked, probes)
        self.assertEqual(blocked["results"][0]["status"], "skipped")
        probes[1]["has_subs"] = False
        post_hooks.set_leads(report, probes)
        self.assertAlmostEqual(probes[1]["j_cut_s"], 4/24)
        post_hooks.apply_mix(report, None, None, 48000, [{}, {"j_cut_frames": 4}])
        self.assertEqual(row["status"], "applied")
        for flag in ("audio_allowed", "audio"):
            edl = deepcopy(self.edl)
            edl["clips"][0]["hooks"] = {flag: False}
            self.assertEqual(schedule(edl, lead)["results"][0]["reason"], "audio_disabled")
        for edit in ({"in": 0, "out": 2}, {"has_dialogue": True}, {"j_cut_s": .1}, {"mute": True}):
            edl = deepcopy(self.edl)
            edl["clips"][1].update(edit)
            self.assertEqual(schedule(edl, lead)["results"][0]["status"], "skipped")

    def test_v2_holds_protect_actual_rhythm_cut(self):
        cfg = {"rhythm": {"mode": "apply", "pacing": "commercial"}}
        report = schedule(self.edl, cue("hold", 1), v2=cfg)
        with patch.object(post_v2_rhythm, "analyze_music_grid", return_value={"beats_s": [2 + 2/24]}):
            plain = post_v2_rhythm.analyze_and_apply_rhythm(self.edl, cfg, base_dir=self.root)
            safe = post_v2_rhythm.analyze_and_apply_rhythm(
                self.edl, cfg, base_dir=self.root, protected_clips=post_hooks.protected(report))
        self.assertTrue(plain["applied"])
        self.assertFalse(safe["applied"])
        self.assertEqual(safe["edl"], self.edl)
        post_hooks.mark_holds(report, safe)
        self.assertEqual(report["results"][0]["protected_cuts"], [1])
        (self.root / "QC").mkdir()
        post_hooks.save(report, self.root)
        self.assertEqual(post_sources.read(self.root / "QC/drama-hooks.json")["applied_count"], 1)


if __name__ == "__main__":
    unittest.main()
