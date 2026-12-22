"""CPU checks for the asset, candidate and two-pass handoff."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from blender_previs import check_180_axis, guide_indices, read_scene, shot_keyframes
from h3_preflight import sha256
from run_previs_shot import prepare, run_stage


class SelectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.root = folder / "take"
        self.spec = folder / "shot.json"
        self.library = folder / "tidal-assets.json"
        self.scene = json.loads((ROOT / "examples/tidal-arch.json").read_text(encoding="utf-8"))
        self.shot = self.scene["shots"][0]
        self.shot["h3"].update(pass1=[96, 64], pass2=[192, 128])
        self.spec.write_text(json.dumps(self.scene))
        self.library.write_bytes((ROOT / "examples/tidal-assets.json").read_bytes())

    def stage(self, stage, dry_run=False, picks=None):
        with redirect_stdout(StringIO()):
            run_stage(self.spec, "T01", self.root, stage, dry_run, picks)

    def render_stub(self, name, *args, dry_run):
        if dry_run:
            return
        if name == "blender_previs.py":
            data = {"shots": [{"id": "T01", "guide_indices": {"start": 0, "mid": 55, "end": 123}}]}
            (self.root / "blender_render_report.json").write_text(json.dumps(data))
            for key in ("start", "mid", "end"):
                for channel in ("whitebox", "depth", "mask_grazer", "mask_observer"):
                    Image.new("RGB", (192, 128)).save(self.root / f"T01_{key}_{channel}.png")
        elif name == "render_flux2_from_previs.py":
            jobs = json.loads((self.root / "flux-jobs.json").read_text(encoding="utf-8"))
            for idx, job in enumerate(jobs):
                Image.new("RGB", (192, 128), (job["seed"], idx, 200)).save(job["out"])
        else:
            self.fail("Unexpected live H3 call")

    def test_middle_state_inheritance_and_axis(self):
        spec, _, _ = read_scene(self.spec)
        actors = {a["id"]: a for a in spec["actors"]}
        first, mid, end = shot_keyframes(self.shot, actors)
        self.assertEqual(first[2]["grazer"]["height_m"], 5.2)
        self.assertEqual(mid[2]["grazer"]["pose"], "stride")
        self.assertEqual(end[2]["grazer"]["pose"], "landing")
        self.assertNotIn("pose", end[2]["observer"])
        self.assertTrue(check_180_axis(spec)["axis_ok"])
        spec["shots"][0]["mid_camera"]["location"] = [10, 8, 1]
        self.assertFalse(check_180_axis(spec)["axis_ok"])

    def test_mid_index_and_seed_checks(self):
        for index in (0, 123, -1, 130, 1.5, True):
            self.shot["mid_frame_idx"] = index
            with self.assertRaisesRegex(ValueError, "mid_frame_idx"):
                guide_indices(self.shot, ["start", "mid", "end"])
        self.shot.pop("mid_frame_idx")
        self.assertEqual(guide_indices(self.shot, ["start", "mid"]), {"start": 0, "mid": 62})
        for seeds in ([], [2, 2], [-1], [2**64], [True]):
            self.shot["flux"]["seeds"] = seeds
            self.spec.write_text(json.dumps(self.scene))
            with self.assertRaisesRegex(ValueError, "seeds"):
                prepare(self.spec, "T01", self.root)

    def test_references_per_view_and_hash(self):
        photo = self.library.parent / "front.png"
        Image.new("RGB", (64, 64), "red").save(photo)
        data = json.loads(self.library.read_text(encoding="utf-8"))
        data["assets"]["archback"]["views"]["front"].update(image="front.png", sha256=sha256(photo))
        self.library.write_text(json.dumps(data))
        _, jobs, source = prepare(self.spec, "T01", self.root)
        self.assertEqual(len(jobs), 6)
        self.assertEqual([job["refs"] for job in jobs], [[]] * 4 + [[str(photo)]] * 2)
        self.assertEqual(source["library"], sha256(self.library))
        actor = source["assets"]["grazer"]
        self.assertEqual(actor["asset"], "archback")
        self.assertEqual(actor["views"]["end"], {"view": "front", "image": str(photo), "sha256": sha256(photo)})
        self.assertEqual(actor["views"]["mid"], {"view": "three_quarter"})
        data["assets"]["warden"]["proxy"]["coat_color"] = "#123456"
        self.library.write_text(json.dumps(data))
        edited = prepare(self.spec, "T01", self.root)[2]
        self.assertNotEqual(edited["library"], source["library"])
        self.assertEqual(edited["assets"]["grazer"], actor)
        self.assertNotEqual(edited["assets"]["observer"]["sha256"], source["assets"]["observer"]["sha256"])
        Image.new("RGB", (64, 64), "blue").save(photo)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            prepare(self.spec, "T01", self.root)

    def test_select_before_dispatch_and_verify_hash(self):
        picks = ["mid=42", "start=41", "end=41"]
        with patch("run_previs_shot.invoke", side_effect=self.render_stub) as call:
            self.stage("previs", True)
            self.assertFalse(self.root.exists())
            self.stage("previs")
            self.stage("keyframes")
            self.assertTrue((self.root / "framing.png").exists())
            self.assertTrue((self.root / "previs-contact.png").exists())
            for stage in ("preview", "resume", "video"):
                with self.assertRaisesRegex(ValueError, "select"):
                    self.stage(stage, True)
            for invalid in ([], picks[:-1], picks + ["mid=42"], ["start=40", "mid=42", "end=41"]):
                with self.assertRaises(ValueError):
                    self.stage("select", picks=invalid)
            self.stage("select", True, picks)
            selection = self.root / "selection.json"
            self.assertFalse(selection.exists())
            self.stage("select", False, picks)
            self.assertTrue((self.root / "selected.png").exists())
            selected = json.loads(selection.read_text(encoding="utf-8"))
            self.assertEqual(selected["source"]["assets"]["grazer"]["views"]["end"]["view"], "front")
            before = call.call_count
            self.stage("keyframes")
            self.assertEqual(call.call_count, before)
            self.assertEqual(json.loads(selection.read_text(encoding="utf-8")), selected)
            for stage in ("video", "preview", "resume"):
                self.stage(stage, True)
                args = call.call_args.args
                def value(flag):
                    return args[args.index(flag) + 1]
                self.assertEqual(value("--mid-frame-idx"), 55)
                for flag, key in (("first", "start_s41"), ("mid", "mid_s42"), ("last", "end_s41")):
                    self.assertEqual(value(f"--{flag}-frame"), self.root / f"T01_{key}_keyframe.png")
                if stage != "video":
                    self.assertEqual(args[0], "run_staged_h3.py")
                    self.assertEqual(value("--stage"), stage)
                    self.assertEqual(value("--checkpoint-dir"), self.root / "checkpoint")
                    self.assertNotIn("--out", args)
                    self.assertNotIn("--review-motion", args)
            selection.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Selection changed"):
                self.stage("video", True)
            self.stage("select", False, picks)
            video = self.root / "T01.mp4"
            video.touch()
            for stage in ("preview", "resume"):
                with self.assertRaisesRegex(FileExistsError, "Video output"):
                    self.stage(stage)
            with patch("run_previs_shot.invoke") as verify:
                self.stage("video")
                self.assertEqual(verify.call_args.args[0], "run_two_pass_fl2va.py")
            video.unlink()
            (self.root / "checkpoint").mkdir()
            with self.assertRaises(FileExistsError):
                self.stage("select", picks=picks)
            with self.assertRaisesRegex(FileExistsError, "resume"):
                self.stage("video")
            Image.new("RGB", (192, 128), "blue").save(self.root / "T01_mid_mask_grazer.png")
            with self.assertRaisesRegex(ValueError, "changed"):
                self.stage("video", True)


if __name__ == "__main__":
    unittest.main()
