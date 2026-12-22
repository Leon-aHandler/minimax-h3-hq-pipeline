"""CPU regression checks for the single-card handoff, media lineage and cut report."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gpu_guard as guard
import config_loader
import optional_models as models
from qa_media import file_hash, write_json
from review_sequence import review, roi_box
from run_auxiliary import artifacts, collect, complete, mask_graph
from run_two_pass import verify_service
from run_two_pass_fl2va import finish_motion


class ProductionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_only_service_we_started(self):
        raw = self.root / "raw"
        stats = {"system": {"argv": ["server", "--output-directory", str(raw)]}}
        verify_service(stats, raw)
        with self.assertRaises(RuntimeError):
            verify_service(stats, self.root)
        with self.assertRaises(RuntimeError):
            verify_service({}, raw)
        stats["system"]["argv"] += ["--output-directory", str(raw)]
        with self.assertRaises(RuntimeError):
            verify_service(stats, raw)

    def test_queue_race_rechecks_finished_job(self):
        lease = Mock()
        with patch.object(guard, "require_idle", side_effect=[guard.GpuBusy(), {}]), \
                patch.object(guard.time, "sleep") as sleep:
            with self.assertRaises(guard.AlreadyComplete):
                guard.acquire_when_idle(lease, {}, 8196, complete=Mock(side_effect=[False, False, False, True]))
            sleep.assert_called_once_with(1800)
            lease.acquire.assert_called_once()
            lease.release.assert_called_once()

    def test_lease_taken_between_probe_and_acquire(self):
        class GpuLeaseConflictError(RuntimeError):
            pass
        lease = Mock()
        lease.acquire.side_effect = [GpuLeaseConflictError(), {"ok": True}]
        with patch.object(guard, "require_idle"), patch.object(guard.time, "sleep") as sleep:
            self.assertTrue(guard.acquire_when_idle(lease, {}, 8196)["ok"])
            sleep.assert_called_once_with(1800)
            lease.release.assert_not_called()

    def test_independent_busy_signals(self):
        lease = Mock(lock_path=self.root / "gpu.lock")
        checks = (Mock(return_value=lease), Mock(return_value={"busy": True}), lambda p: p == 8192,
                  Mock(return_value={"locked": True, "stale": True}))
        with patch.object(guard, "load_gpu_lease_tools", return_value=checks), \
                patch.object(guard.subprocess, "check_output", return_value="11000, 12227, 99"):
            state = guard.snapshot({"ports": {"other": 8192}}, 8196)
            self.assertEqual(set(state["reasons"]), {"lease", "port 8192", "memory", "load"})
            lease.acquire.assert_not_called()

    def test_copy_and_receipt(self):
        raw = self.root / "raw"
        raw.mkdir()
        clip = raw / "video.mp4"
        clip.write_bytes(b"content")
        out = self.root / "take.mp4"
        def named(name, identity="pixel digest"):
            return guard.OutputReceipt(self.root, [out], {
                "1": {"class_type": "LoadImage", "inputs": {"image": name}},
                "2": {"class_type": "LoadAudio", "inputs": {"audio": "guide.wav"}},
            }, {name: identity, "guide.wav": "pcm digest"})
        receipt = named("one.png")
        self.assertFalse(receipt.complete())
        guard.copy_new(clip, out, raw)
        with self.assertRaises(FileExistsError):
            guard.copy_new(clip, out, raw)
        with self.assertRaises(ValueError):
            guard.copy_new(out, raw / "fail.mp4", raw)
        receipt.save({"done": True})
        self.assertTrue(named("another-take.png").complete())
        with self.assertRaises(FileExistsError):
            named("one.png", "changed").complete()
        out.write_bytes(b"changed")
        with self.assertRaises(FileExistsError):
            receipt.complete()

    def test_model_integrity(self):
        src = self.root / "test.bin"
        src.write_bytes(b"abcd")
        with patch.object(models, "root_dir", return_value=self.root), \
                patch.dict(models.MODELS, {"test": (src.name, "unused", 4, file_hash(src))}):
            self.assertEqual(models.verified_path("test"), src)
            src.write_bytes(b"efgh")
            with self.assertRaises(ValueError):
                models.verified_path("test")

    def test_missing_coordinator_cannot_go_around_lock(self):
        with self.assertRaises(RuntimeError):
            config_loader.load_gpu_lease_tools({"drama_studio_root": str(self.root / "missing"),
                                                "gpu_idle": {"require_shared_lease": True}})
        factory, _, _, _ = config_loader.load_gpu_lease_tools(
            {"drama_studio_root": "", "runtime_dir": str(self.root)})
        lease = factory("local", 8196, "test")
        lease.acquire()
        write_json(lease.lock_path, {"owner": "another process"})
        self.assertFalse(lease.release())
        self.assertTrue(lease.lock_path.exists())

    def test_finish_missing_motion_only_once(self):
        write_json(self.root / "workflow-api.json", {})
        info = dict(evidence_dir=str(self.root), out="b.mp4", pass1_out="a.mp4")
        with patch("review_motion.review_motion", return_value={"cues": []}) as render:
            finish_motion(info, 22)
            self.assertIn("motion_report", info)
            write_json(self.root / "motion.json", {"cues": []})
            (self.root / "motion-contact.png").touch()
            finish_motion(info, 22)
            render.assert_called_once()

    def test_sam_and_depth(self):
        with self.assertRaises(ValueError):
            mask_graph("sam", "clip.mp4")
        with self.assertRaises(ValueError):
            mask_graph("depth", "clip.mp4", resolution=150)
        sam = mask_graph("sam", "clip.mp4", "white.png")
        self.assertEqual(sam["5"]["inputs"]["initial_mask"], ["4", 0])
        self.assertEqual(mask_graph("depth", "video.mp4")["4"]["inputs"]["mode"], "mono")

    def test_collect_masks_requires_exact_set_and_shape(self):
        raw, out = self.root / "raw", self.root / "result"
        raw.mkdir()
        out.mkdir()
        spec = {"mode": "depth", "media": {"frames": 2, "size": [16, 8]}}
        files = [{"filename": f"{i}.png"} for i in (1, 2)]
        history = {"outputs": {"8": {"images": files}}}
        for i in (1, 2):
            Image.new("L", (16, 8), 255 if i == 1 else 0).save(raw / f"{i}.png")
        result = collect(self.root, history, spec, out, out)
        self.assertEqual(result["empty_frames"], [1])
        write_json(out / "result.json", {"spec": spec, **result})
        self.assertTrue(complete(out, spec))
        del result["files"]["masks/000001.png"]
        write_json(out / "result.json", {"spec": spec, **result})
        with self.assertRaises(ValueError):
            complete(out, spec)
        files[0]["filename"] = "../result/masks/000000.png"
        with self.assertRaises(ValueError):
            artifacts(self.root, history, "8", ".png")

    def test_sequence_uses_trimmed_runtime_and_rejected_attempts(self):
        root = self.root
        native = ROOT / "samples" / "pass2-latent-refine-native-av.mp4"
        shots = [{"id": "A", "scene": "car", "file": str(native), "elapsed_s": 10,
                  "assets": {"driver": "v1"}, "in": 1, "out": 25,
                  "subject_roi": [.2, .1, .8, .85], "rejected": [
                      {"reason": "motion", "run": "reject"}]},
                 {"id": "B", "scene": "car", "checkpoint": "test", "in": 30, "out": 54,
                  "assets": {"driver": "v2"}}]
        for stage, name in (("preview","preview.mp4"), ("resume","final.mp4")):
            (root / "test" / stage).mkdir(parents=True)
            (root / "test" / name).write_bytes(native.read_bytes())
            write_json(root / "test" / stage / "result.json", {"elapsed_s": 5, "sha256": file_hash(native)})
        write_json(root / "reject" / "workflow-api.json", {})
        write_json(root / "reject" / "result.json", {"elapsed_s": 4})
        write_json(root / "shots.json", {"shots": shots})
        stats = review(root / "shots.json", root / "review")
        self.assertEqual(stats["elapsed_per_used_second"], 12)
        self.assertEqual(stats["reasons"], {"motion": 1})
        result = json.loads((root / "review" / "review.json").read_text(encoding="utf-8"))
        self.assertEqual(result["shots"][0]["marks"], [1, 13, 24])
        self.assertIn("driver 版本变化", result["shots"][1]["flags"])
        self.assertTrue((root / "review" / "match-002.json").exists())
        with self.assertRaises(FileExistsError):
            review(root / "shots.json", root / "review")

    def test_bad_bounds_and_ids(self):
        for bad in ([0, 0, 0, 1], [float("nan"), 0, .5, 1], [0, -.5, 1, 1]):
            with self.assertRaises(ValueError):
                roi_box(bad, (100, 80))
        write_json(self.root / "input.json", {"shots": [{"id": "A"}, {"id": "A"}]})
        with self.assertRaises(ValueError):
            review(self.root / "input.json", self.root / "out")
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
