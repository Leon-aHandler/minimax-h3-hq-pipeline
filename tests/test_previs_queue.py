"""Exercise the Flux lease boundary with fake jobs, no graphics card or server."""
import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gpu_guard
import blender_previs
import config_loader
import render_flux2_from_previs as flux


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.image = self.raw / "white.png"
        self.result = self.raw / "result.png"
        for path, color in ((self.image, "white"), (self.result, "blue")):
            Image.new("RGB", (64, 32), color).save(path)
        self.jobs = [dict(name=f"start_s{i}", prompt="Sun", seed=i, whitebox=str(self.image),
                          refs=[], out=str(self.root / f"out{i}.png")) for i in (1, 2)]
        self.batch = self.root / "jobs.json"
        self.batch.write_text(json.dumps(self.jobs))
        self.prepared = flux.prepare_jobs(self.jobs, 64, 32, 4)
        self.cfg = {"ports": {"comfyui": 8196}, "runtime_dir": str(self.root),
                    "extra_model_paths": str(self.root / "unused")}
        self.argv = ["flux", "--jobs", str(self.batch), "--width", "64", "--height", "32"]

    def test_poll_then_other_client_completes(self):
        factory = MagicMock()
        lease = factory.return_value

        def other_client(_):
            for job in self.prepared:
                flux.publish_candidate(job, self.result)

        with (patch.object(sys, "argv", self.argv), patch.object(flux, "load_config", return_value=self.cfg),
              patch.object(flux, "load_gpu_lease_tools", return_value=(factory, None, None, None)),
              patch.object(gpu_guard, "require_idle", side_effect=gpu_guard.GpuBusy("busy")),
              patch.object(gpu_guard.time, "sleep", side_effect=other_client) as sleep,
              patch.object(flux.subprocess, "Popen") as launch, redirect_stdout(StringIO()) as out):
            flux.main()
        sleep.assert_called_once_with(1800)
        launch.assert_not_called()
        lease.acquire.assert_not_called()
        lease.release.assert_not_called()
        self.assertTrue(json.loads(out.getvalue())["skipped"])

    def test_client_finishes_during_lease_race(self):
        lease = MagicMock()

        def acquire():
            for job in self.prepared:
                flux.publish_candidate(job, self.result)
            return {"lease": "local"}

        lease.acquire.side_effect = acquire
        with patch.object(gpu_guard, "require_idle"), self.assertRaises(gpu_guard.AlreadyComplete):
            gpu_guard.acquire_when_idle(lease, self.cfg, 8196, complete=lambda: flux.batch_complete(self.prepared))
        lease.release.assert_called_once()

    def test_only_pending_candidate_submitted(self):
        flux.publish_candidate(self.prepared[0], self.result)
        self.assertFalse(flux.batch_complete(self.prepared))
        hist = {"outputs": {"13": {"images": [{"subfolder": "", "filename": self.result.name}]}}}
        with (patch.object(flux.aiohttp, "ClientSession") as session,
              patch.object(flux, "submit_and_wait", new=AsyncMock(return_value=hist)) as submit,
              redirect_stdout(StringIO())):
            client = session.return_value.__aenter__.return_value
            client.get = MagicMock()
            client.get.return_value.__aenter__.return_value.status = 200
            client.get.return_value.__aenter__.return_value.json = AsyncMock(return_value={
                "system": {"argv": ["--output-directory", str(self.raw)]}})
            results = asyncio.run(flux.run_jobs("local", self.prepared, self.root, 64, 32, 4))
        self.assertTrue(results[0]["skipped"])
        submit.assert_awaited_once()
        self.assertEqual(submit.await_args.args[2]["7"]["inputs"]["noise_seed"], 2)
        self.assertTrue(flux.batch_complete(self.prepared))

    def test_reject_unrelated_or_mutated_files(self):
        last = self.prepared[-1]
        out = Path(last["out"])
        out.touch()
        with self.assertRaises(FileExistsError):
            flux.batch_complete(self.prepared)
        out.unlink()
        flux.publish_candidate(last, self.result)
        with self.assertRaisesRegex(ValueError, "Different Flux"):
            flux.batch_complete(flux.prepare_jobs(self.jobs, 64, 32, 5))
        out.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "output changed"):
            flux.batch_complete(self.prepared)
        self.image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "reference changed"):
            flux.batch_complete(self.prepared)

    def test_blender_optional_engines_wait_once_cpu_never_waits(self):
        spec = self.root / "spec.json"
        spec.write_text(json.dumps({"scene_id": "sea", "shots": [{"id": "T1", "camera": {}}]}))
        self.cfg["blender"] = sys.executable  # Mock the actual render below.
        factory = MagicMock()
        lease = factory.return_value
        lease.acquire.return_value = {"purpose": "test"}
        lease.release.return_value = True

        def rendered(*args):
            dest = args[-1]
            dest.mkdir(exist_ok=True)
            for name in ("blender_render_report.json", "floorplan_overhead.png", "axis_check.json",
                         "sea.blend", "T1_start_whitebox.png", "T1_start_depth.png"):
                (dest / name).touch()

        with (patch.object(config_loader, "load_config", return_value=self.cfg),
              patch.object(config_loader, "load_gpu_lease_tools", return_value=(factory, None, None, None)),
              patch.object(gpu_guard, "require_idle") as idle, redirect_stdout(StringIO()),
              patch.object(blender_previs, "render_scene", side_effect=rendered) as render):
            for engine in ("cycles_cpu", "cycles_gpu", "eevee"):
                argv = ["previs", "--spec", str(spec), "--out-dir", str(self.root / engine), "--engine", engine]
                with patch.object(sys, "argv", argv):
                    blender_previs.main()
                    if engine == "cycles_cpu":
                        idle.assert_not_called()
                    else:
                        blender_previs.main()  # Verified previous result, no second launch.
        self.assertEqual(render.call_count, 3)
        self.assertEqual(idle.call_count, 2)
        self.assertEqual(lease.acquire.call_count, 2)
        self.assertEqual(lease.release.call_count, 2)


if __name__ == "__main__":
    unittest.main()
