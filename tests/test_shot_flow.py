"""Exercise shot checks and the three-stage handoff without GPU or Blender."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from h3_preflight import preflight, shot_warnings
from lint_h3_cinema import lint_h3_project
from run_previs_shot import prepare, run_stage
from run_two_pass_fl2va import build_fl2va_two_pass_graph


def graph(**kwargs):
    return build_fl2va_two_pass_graph(
        (960, 544), (1440, 832), 73, (101, 102),
        (ROOT / "prompts/rainy-car-dialogue-v1.txt").read_text(encoding="utf-8"),
        "first.png", **kwargs,
    )


class PreflightTests(unittest.TestCase):
    def test_duration_scale_lock_and_edit_rhythm(self):
        prompt = "Dolly back from her shoulders. Keep the exact people, clothing, scale and light."
        self.assertEqual({w[0] for w in shot_warnings(prompt, 73)},
                         {"H3_DURATION_RANGE", "H3_SCALE_MOTION_CONFLICT"})
        self.assertFalse(shot_warnings(prompt.replace(", scale", ""), 124))
        shots = [{"id": str(i), "frames": 124, "prompt": prompt} for i in range(5)]
        edit = {"shots": {str(i): {"stop_frame": 30 + i * 20} for i in range(5)}}
        issues = lint_h3_project({"shots": shots}, edit_plan=edit)["issues"]
        self.assertFalse(any("UNIFORM" in issue["code"] for issue in issues))

    def test_scheduler_and_invalid_values(self):
        for d in (0.34, 0.35, 0.36):
            self.assertEqual(preflight(graph(denoise=d))["pass2_schedule_total_steps"], 11)
        for d in (0, -0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                preflight(graph(denoise=d))

    def test_image_report(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            Image.new("RGB", (384, 512)).save(path)
            plan = preflight(graph(last_frame_name=path.name), {"first": path, "last": path})
            self.assertEqual(plan["images"]["last"]["size"], [384, 512])
            self.assertEqual(sum("H3_ASPECT" in w for w in plan["warnings"]), 2)
            self.assertTrue(any("H3_DUPLICATE" in w for w in plan["warnings"]))

    def test_guides_reach_both_passes_and_midpoint_tracks_length(self):
        nodes = graph(mid_frame_name="mid.png", last_frame_name="last.png",
                      audio_guide_name="audio.wav", keep_pass1_mp4=True)
        for base, mid, audio, guider in (("5", "35", "38", "6"), ("31", "36", "39", "32")):
            self.assertEqual(nodes[base]["inputs"]["last_frame"], ["33", 0])
            self.assertEqual(nodes[mid]["inputs"]["frame_idx"], 36)
            self.assertEqual(nodes[mid]["inputs"]["positive"], [base, 0])
            self.assertEqual(nodes[audio]["inputs"]["positive"], [mid, 0])
            self.assertEqual(nodes[guider]["inputs"]["conditioning"], [audio, 0])
        self.assertIn("14", nodes)
        self.assertNotIn("14", graph())
        for idx in (-74, -73, -1, 0, 72, 73):
            with self.assertRaises(ValueError):
                graph(mid_frame_name="mid.png", last_frame_name="last.png", mid_frame_idx=idx)


class HandoffTests(unittest.TestCase):
    def test_stages_are_separate_and_only_flux_outputs_can_feed_h3(self):
        spec = ROOT / "examples/gym-pullback.json"
        with TemporaryDirectory() as tmp, patch("run_previs_shot.invoke") as invoke:
            work = Path(tmp) / "shot"
            h3, jobs, _ = prepare(spec, "M01", work)

            def produce(name, *args, dry_run):
                if dry_run:
                    return
                im = Image.new("RGB", h3["pass2"])
                if name == "blender_previs.py":
                    (work / "blender_render_report.json").write_text('{"shots":[{"id":"M01"}]}')
                    for job in jobs:
                        im.save(job["whitebox"])
                        im.save(work / (job["name"] + "_depth.png"))
                elif name == "render_flux2_from_previs.py":
                    for job in jobs:
                        im.save(job["out"])
                else:
                    self.fail("Unexpected real video generation")

            invoke.side_effect = produce
            run_stage(spec, "M01", work, "previs", False)
            with self.assertRaisesRegex(ValueError, "keyframes"):
                run_stage(spec, "M01", work, "video", True)
            run_stage(spec, "M01", work, "keyframes", False)
            self.assertTrue((work / "framing.png").exists())
            run_stage(spec, "M01", work, "video", True)
            args = invoke.call_args.args
            self.assertIn("--review-motion", args)
            for i, flag in enumerate(("--first-frame", "--last-frame")):
                self.assertEqual(args[args.index(flag) + 1], Path(jobs[i]["out"]))
            Image.new("RGB", h3["pass2"], "red").save(jobs[0]["out"])
            with self.assertRaisesRegex(ValueError, "unchanged"):
                run_stage(spec, "M01", work, "video", True)
            (work / "flux-jobs.json").write_text(json.dumps([]))
            with self.assertRaisesRegex(ValueError, "Flux jobs"):
                run_stage(spec, "M01", work, "keyframes", True)
