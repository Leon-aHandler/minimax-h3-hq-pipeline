"""RTX VSR tests. Mocked GPU orchestration and CPU-only FFmpeg media checks."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gpu_guard
import qa_media as qa
import run_rtx_vsr as vsr


class VsrGuardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).parent)))
        self.source = self.root / "input.mp4"
        self.output = self.root / "output.mp4"
        self.source.write_bytes(b"source")
        self.cfg = {"ports": {"rtx_vsr": 8197}, "runtime_dir": str(self.root)}
        self.lease = Mock(lock_path=self.root / "gpu.lock")
        self.lease.acquire.return_value = {"port": 8197}
        self.lease.release.return_value = True
        self.port = Mock(return_value=False)
        tools = (Mock(return_value=self.lease), None, self.port, Mock(return_value={}))
        self.enterContext(patch.object(vsr, "load_config", return_value=self.cfg))
        self.enterContext(patch.object(vsr, "load_gpu_lease_tools", return_value=tools))
        self.check = self.enterContext(patch.object(
            vsr, "source_evidence", side_effect=lambda p, n: {"sha256": vsr.file_hash(p), "frames": n, "fps": 24}
        ))
        self.idle = self.enterContext(patch.object(gpu_guard, "require_idle"))
        self.sleep = self.enterContext(patch.object(gpu_guard.time, "sleep"))
        self.thread = self.enterContext(patch.object(vsr, "Thread")).return_value
        self.spawn = self.enterContext(patch.object(vsr.subprocess, "Popen"))
        self.proc = self.spawn.return_value
        self.proc.pid = 808
        self.proc.poll.return_value = None
        self.proc.terminate.side_effect = lambda: setattr(self.proc.poll, "return_value", 0)
        self.http = self.enterContext(patch.object(vsr, "api"))

    def invoke(self, *extra):
        argv = ["run_rtx_vsr.py", "--source", str(self.source), "--output", str(self.output), *extra]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as text:
            vsr.main()
        return json.loads(text.getvalue())

    def finish_elsewhere(self, *_):
        self.output.write_bytes(b"final")
        nodes = vsr.make_graph(vsr.file_hash(self.source), 1.25)
        gpu_guard.OutputReceipt(self.root, [self.output], nodes).save({"output": str(self.output)})

    def test_completed_job_and_different_recipe_or_bytes(self):
        self.finish_elsewhere()
        self.assertTrue(self.invoke()["skipped"])
        for extra in (("--scale", "1.5"), ("--quality", "HIGH"), ("--frames", "141")):
            with self.assertRaises(FileExistsError):
                self.invoke(*extra)
        self.source.write_bytes(b"different movie")
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.source.write_bytes(b"source")
        self.output.write_bytes(b"replaced")
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.assertEqual(self.output.read_bytes(), b"replaced")
        self.idle.assert_not_called()
        self.spawn.assert_not_called()

    def test_reject_invalid_frames_before_gpu(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.invoke("--frames", "0")
        self.check.assert_not_called()
        self.check.side_effect = ValueError("wrong length")
        with self.assertRaisesRegex(ValueError, "wrong length"):
            self.invoke("--frames", "73")
        self.assertEqual(self.check.call_args.args[1], 73)
        self.idle.assert_not_called()
        self.spawn.assert_not_called()

    def test_other_job_finishes_during_default_wait(self):
        self.idle.side_effect = gpu_guard.GpuBusy("queue")
        self.sleep.side_effect = self.finish_elsewhere
        self.assertTrue(self.invoke()["skipped"])
        self.sleep.assert_called_once_with(1800)
        self.lease.acquire.assert_not_called()
        self.thread.start.assert_not_called()
        self.spawn.assert_not_called()

    def test_result_appears_as_we_get_the_lease(self):
        self.lease.acquire.side_effect = self.finish_elsewhere
        self.assertTrue(self.invoke()["skipped"])
        self.lease.release.assert_called_once_with()
        self.thread.start.assert_not_called()
        self.spawn.assert_not_called()

    def test_unknown_output_appears_after_idle(self):
        self.idle.side_effect = lambda *_: self.output.write_bytes(b"other job")
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.assertEqual(self.output.read_bytes(), b"other job")
        self.lease.acquire.assert_not_called()
        self.spawn.assert_not_called()

    def test_service_replaced_during_schema_checks_never_gets_prompt(self):
        ours = {"system": {"argv": ["--output-directory", str(self.root / "raw")]}}
        other = {"system": {"argv": ["--output-directory", str(self.root / "foreign")]}}
        for replies in ([other], [ours, {"LoadVideo": {}}, other]):
            self.http.reset_mock()
            self.http.side_effect = replies
            with self.assertRaisesRegex(RuntimeError, "Another ComfyUI"):
                vsr.render("local", self.root, self.proc, {"6": {"class_type": "LoadVideo"}})
            self.assertNotIn("/prompt", [c.args[1] for c in self.http.call_args_list])

    def test_success_receipt_published_before_release_then_skipped(self):
        def publish(*_):
            self.output.write_bytes(b"verified")
            return {"output": str(self.output)}

        def release():
            self.assertTrue(list(self.root.glob("generation-receipts/*.json")))
            return True

        self.lease.release.side_effect = release
        with patch.object(vsr, "render", return_value=(self.root / "candidate.mp4", {})), \
                patch.object(vsr, "publish", side_effect=publish):
            self.assertEqual(self.invoke()["output"], str(self.output))
            self.assertTrue(self.invoke()["skipped"])
        self.assertEqual(self.spawn.call_count, 1)
        self.lease.release.assert_called_once_with()
        self.proc.terminate.assert_called_once_with()

    def test_publish_failure_releases_without_receipt(self):
        with patch.object(vsr, "render", return_value=(self.root / "candidate.mp4", {})), \
                patch.object(vsr, "publish", side_effect=RuntimeError("QA failed")), \
                self.assertRaisesRegex(RuntimeError, "QA failed"):
            self.invoke()
        self.lease.release.assert_called_once_with()
        self.assertFalse(list(self.root.glob("generation-receipts/*.json")))
        self.assertFalse(self.output.exists())

    def test_late_collision_cannot_replace_existing_video(self):
        self.output.write_bytes(b"other video")
        (self.root / "gpu.csv").write_text("local_time,used_mib\n2026-01-01T00:00:00+00:00,1000\n")
        measurements = dict(server_execution_start_ms=0, server_execution_success_ms=2_000_000_000_000)

        def verify(_source, _before, _candidate, staged, *_):
            staged.write_bytes(b"ours")
            return {}

        with patch.object(vsr, "verify", side_effect=verify), self.assertRaises(FileExistsError):
            vsr.publish(self.root, self.source, self.source, {}, self.source, measurements, self.output, 1.25, "ULTRA")
        self.assertEqual(self.output.read_bytes(), b"other video")


@unittest.skipUnless(qa.FFMPEG.is_file() and qa.FFPROBE.is_file(), "FFmpeg and FFprobe required")
class VsrMediaTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).parent)))

    def clip(self, name, frames, size, fps=24, audio="aac"):
        path = self.root / name
        qa.ff(
            "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000",
            "-t", f"{frames / fps:.9f}", "-c:v", "libx264", "-threads:v", 2, "-pix_fmt", "yuv420p",
            "-ac", 2, "-c:a", audio, path,
        )
        return path

    def test_short_and_long_shots_preserve_original_packets_and_timestamps(self):
        for count in (22, 141):
            with self.subTest(frames=count):
                source = self.clip(f"source-{count}.mp4", count, "128x64")
                # Synthetic scaled-size candidate with unrelated audio. Only the original AAC may survive.
                candidate = self.clip(f"candidate-{count}.mp4", count, "160x80", audio="alac")
                before = vsr.source_evidence(source, count)
                stage = self.root / f"stage-{count}.mp4"
                result = vsr.verify(source, before, candidate, stage, stage, 1.25, "ULTRA")
                after = result["output"]
                self.assertEqual((after["frames"], after["fps"]), (count, 24))
                self.assertEqual(after["frame_pts_s"], before["frame_pts_s"])
                self.assertEqual(after["decoded_stereo_pcm_sha256"], before["decoded_stereo_pcm_sha256"])
                self.assertEqual(result["original_aac_packets_byte_and_timing_identical"], len(vsr.aac_packets(source)))
                self.assertEqual(result["output_size"], [160, 80])

    def test_reject_wrong_duration_rate_and_source_codec(self):
        source = self.clip("source.mp4", 22, "128x64")
        with self.assertRaisesRegex(ValueError, "124 regularly timed"):
            vsr.source_evidence(source, 124)
        with self.assertRaisesRegex(ValueError, "24fps"):
            vsr.source_evidence(self.clip("wrong-rate.mp4", 22, "128x64", fps=25), 22)
        with self.assertRaisesRegex(ValueError, "AAC"):
            vsr.source_evidence(self.clip("lossless.mp4", 22, "128x64", audio="alac"), 22)
        before = vsr.source_evidence(source, 22)
        candidate = self.clip("truncated.mp4", 21, "160x80")
        with self.assertRaisesRegex(ValueError, "22 regularly timed"):
            vsr.verify(source, before, candidate, self.root / "stage.mp4", self.root / "out.mp4", 1.25, "ULTRA")
