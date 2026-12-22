"""CPU-only checks against miniature, isolated run directories."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from summarize_run import summarize


class SummarizeRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.attempt = Path(temp.name) / "run-example"
        self.attempt.mkdir()
        self.raw = self.attempt.parent / "raw" / "test" / "pass2_00009_.mp4"
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(b"take9")
        self.copy = self.attempt / "shot.pending.mp4"
        self.save("result.json", {"out": str(self.copy), "bytes": 5, "elapsed_s": 9})
        self.save("history.json", {
            "outputs": {"28": {"images": [{"filename": self.raw.name, "subfolder": "test"}]}},
            "status": {"messages": [["execution_start", {"timestamp": 100}],
                                    ["execution_success", {"timestamp": 8100}]]},
        })
        (self.attempt / "gpu.csv").write_text("node,used_mib\n", encoding="utf-8")
        self.workflow(["5", "10", "22", "31", "25", "28"])

    def save(self, name, data):
        (self.attempt / name).write_text(json.dumps(data), encoding="utf-8")

    def workflow(self, ids, end="execution_success"):
        nodes = {n: {"inputs": {}} for n in ids}
        if "31" in nodes:
            nodes["5"]["inputs"] = {"first_frame": ["30", 0], "last_frame": ["33", 0], "length": 107}
        self.save("workflow-api.json", nodes)
        events = [{"event": "executing", "monotonic_s": i, "data": {"node": n, "prompt_id": "test"}}
                  for i, n in enumerate(ids)]
        if end:
            events.append({"event": end, "monotonic_s": len(ids), "data": {"prompt_id": "test"}})
        (self.attempt / "events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")

    def test_historical_fl2va_moved_copy_and_empty_monitor(self):
        result = summarize(self.attempt)
        self.assertFalse((self.attempt / "performance-summary.json").exists())
        self.assertEqual(result["config"]["frames"], 107)
        self.assertEqual(result["config"]["mode"], "FL2VA")
        self.assertEqual(result["elapsed_s"], 9)
        self.assertEqual(result["server_seconds"], 8)
        self.assertIsNone(result["whole_card_peak_mib"])
        self.assertEqual(result["gpu_samples"], 0)
        self.assertNotIn("pass1_decode_and_save", result["stages"])
        self.assertEqual(result["stages"]["pass2_conditioning"], 1)
        self.assertEqual(list(result["outputs"]), ["28"])
        self.assertEqual(result["outputs"]["28"]["sha256"], hashlib.sha256(b"take9").hexdigest())

    def test_fl2va_stale_destination_is_never_evidence(self):
        self.copy.write_bytes(b"takeX")
        self.raw.write_bytes(b"truncated")
        output = summarize(self.attempt)["outputs"]["28"]
        self.assertEqual(output["status"], "size_mismatch")
        self.assertIsNone(output["sha256"])
        self.raw.unlink()
        output = summarize(self.attempt)["outputs"]["28"]
        self.assertEqual(output["status"], "missing")
        self.assertIsNone(output["sha256"])

    def test_retained_first_pass_and_guides(self):
        self.workflow(["5", "35", "38", "10", "11", "14", "22", "31", "36", "39", "25", "28"])
        self.save("configuration.json", {"audio_guide": "voice.wav"})
        first = self.raw.with_name("pass1.mp4")
        first.write_bytes(b"first")
        self.save("history.json", {"outputs": {"14": {"images": [{"filename": first.name, "subfolder": "test"}]}}})
        result = summarize(self.attempt)
        self.assertEqual(result["config"]["mode"], "FL2VA")
        self.assertEqual(result["config"]["audio_guide"], "voice.wav")
        self.assertEqual(result["outputs"]["14"]["sha256"], hashlib.sha256(b"first").hexdigest())
        self.assertEqual(result["stages"]["pass1_decode_and_save"], 2)
        self.assertEqual(result["stages"]["pass2_conditioning"], 3)
        self.assertEqual(result["stages"]["pass2_sampler"], 1)

    def test_t2va_cli_retains_exports_and_config(self):
        self.workflow(["5", "10", "14", "22", "25", "28"])
        (self.attempt / "result.json").unlink()
        (self.attempt / "gpu.csv").write_text("node,used_mib\n10,400\n25,500\n", encoding="utf-8")
        self.copy.write_bytes(b"first")
        self.save("exports.json", {"14": {"copy": str(self.copy), "bytes": 5},
                                   "28": {"copy": str(self.raw), "bytes": 5}})
        self.save("configuration.json", {"recipe": "turbo"})
        run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPTS / "summarize_run.py"), str(self.attempt)],
                             capture_output=True, check=True)
        result = json.loads((self.attempt / "performance-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(run.stdout), result)
        self.assertEqual(result["config"], {"recipe": "turbo"})
        self.assertEqual(result["whole_card_peak_mib"], 500)
        self.assertEqual(result["node_durations"]["10"]["sampled_peak_mib"], 400)
        self.assertEqual(result["outputs"]["14"]["sha256"], hashlib.sha256(b"first").hexdigest())
        self.assertNotIn("pass2_conditioning", result["stages"])

    def test_incomplete_logs_do_not_imply_success(self):
        (self.attempt / "history.json").unlink()
        (self.attempt / "result.json").unlink()
        for end in (None, "execution_interrupted"):
            self.workflow(["5", "10", "25", "28"], end)
            result = summarize(self.attempt)
            self.assertEqual(result["status"], end or "incomplete")
            self.assertIsNone(result["server_seconds"])
            self.assertEqual(result["outputs"]["28"]["status"], "missing")

    def test_attempt_stopped_before_submission(self):
        for name in ("events.jsonl", "history.json", "result.json", "gpu.csv"):
            (self.attempt / name).unlink()
        result = summarize(self.attempt)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["prompt_id"])
        self.assertEqual(result["stages"], {})


if __name__ == "__main__":
    unittest.main()
