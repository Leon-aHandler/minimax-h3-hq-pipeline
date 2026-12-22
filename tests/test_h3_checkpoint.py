"""CPU-only graph, integrity and ComfyUI H3 NestedTensor round trips."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from config_loader import load_config
from h3_checkpoint import seal, split_graph, verify
from h3_checkpoint_node import FILENAME, restore_av, shapes, store_av
from h3_checkpoint_server import isolated_args
from h3_preflight import sha256
from run_two_pass import write_json
from run_two_pass_fl2va import build_fl2va_two_pass_graph
from run_staged_h3 import _completed, _render, main, parse_args


def graph(**kwargs):
    return build_fl2va_two_pass_graph(
        (64, 32), (96, 64), 22, kwargs.pop("seeds", (101, 102)), "fixture", "first.png",
        keep_pass1_mp4=True, **kwargs,
    )


class GraphTests(unittest.TestCase):
    def test_two_native_passes_preserve_all_guides(self):
        original = graph(mid_frame_name="mid.png", last_frame_name="last.png", audio_guide_name="guide.wav")
        p1, p2 = split_graph(original, {}, "a" * 64)
        self.assertNotIn("25", p1)
        self.assertNotIn("10", p2)
        self.assertNotIn("5", p2)
        self.assertEqual(original["22"]["inputs"]["samples"], ["10", 0])
        self.assertEqual(p1["900"]["inputs"]["samples"], ["10", 0])
        self.assertEqual(p1["11"]["inputs"]["samples"], ["900", 0])
        self.assertEqual(p1["12"]["inputs"]["samples"], ["900", 0])
        self.assertEqual(p2["22"]["inputs"]["samples"], ["901", 0])
        self.assertEqual(p1["900"]["inputs"]["signature"], p2["901"]["inputs"]["signature"])
        for key in ("23", "24", "25", "27", "29", "28", "31", "32", "33", "34", "36", "37", "39"):
            self.assertEqual(p2[key], original[key])
        for stage in (p1, p2):
            for node in stage.values():
                for ref in node["inputs"].values():
                    if isinstance(ref, list):
                        self.assertIn(ref[0], stage)

    def test_single_guide_base_and_seed_policy(self):
        p1, p2 = split_graph(graph(recipe="base"), {})
        self.assertNotIn("20", p2)
        self.assertEqual(p2["32"]["inputs"]["conditioning"], ["31", 0])
        self.assertEqual(p1, split_graph(graph(recipe="base", seeds=(101, 999), denoise=.26), {})[0])
        self.assertNotEqual(p1, split_graph(graph(recipe="base", seeds=(102, 102)), {})[0])
        self.assertNotEqual(p1, split_graph(graph(recipe="base"), {"first": "changed"})[0])
        self.assertNotEqual(p1, split_graph(graph(), {})[0])
        with self.assertRaises(ValueError):
            shapes(960, 544, 125)

    def test_cli_dry_run_does_not_render(self):
        with TemporaryDirectory(dir=ROOT) as tmp, patch("run_staged_h3._render") as render:
            path = Path(tmp)
            Image.new("RGB", (64, 32)).save(path / "first.png")
            args = ["--dry-run", "--checkpoint-dir", str(path / "shot"),
                    "--first-frame", str(path / "first.png"),
                    "--prompt-file", str(ROOT / "prompts/rainy-car-dialogue-v1.txt")]
            opts = load_config()
            opts["extra_model_paths"] = str(path / "no-yaml")
            with patch("run_staged_h3.load_config", return_value=opts):
                with redirect_stdout(StringIO()) as output:
                    main(args + ["--stage", "preview"])
                self.assertIn("901", json.loads(output.getvalue())["resume"])
                self.assertFalse((path / "shot").exists())
                with patch("run_staged_h3._environment", return_value={}):
                    with self.assertRaisesRegex(ValueError, "unfinished"):
                        main(args + ["--stage", "resume"])
            render.assert_not_called()

    def test_isolated_node_path_and_no_external_whitelist(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            paths = base / "models.yaml"
            paths.write_text("paths:\n  vae: foo\n")
            cfg = {"comfyui_root": str(base), "extra_model_paths": str(paths)}
            options = isolated_args(cfg, base)
            self.assertEqual(options[-2:], ("--whitelist-custom-nodes", "h3_checkpoint_node.py"))
            self.assertEqual([f.name for f in (base / "server/custom_nodes").iterdir()], [options[-1]])
            for bad in (paths, base / "extra_model_paths.yaml"):
                bad.write_text("paths:\n  custom_nodes: external\n")
                with self.assertRaisesRegex(ValueError, "model-only"):
                    isolated_args(cfg, base)
                bad.write_text("paths:\n  vae: foo\n")


class LatentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_config()
        root = Path(cfg["comfyui_root"])
        if not (root / "comfy/nested_tensor.py").is_file():
            raise unittest.SkipTest("Local ComfyUI is needed for H3 AV round trips")
        sys.path.insert(0, str(root))
        cls.addClassCleanup(sys.path.remove, str(root))
        import torch
        from comfy.nested_tensor import NestedTensor
        cls.torch = torch
        cls.pair = NestedTensor

    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / FILENAME
        self.inputs = {"first": "test"}
        self.p1 = split_graph(graph(), self.inputs)[0]
        self.signature = self.p1["900"]["inputs"]["signature"]
        shape = shapes(64, 32, 22)
        t = self.torch
        video = t.randn(shape["video"], dtype=t.bfloat16).flip(2)
        audio = t.randn(shape["audio"], dtype=t.float32)
        self.latent = {"samples": self.pair([video, audio]), "batch_index": [0],
                       "noise_mask": t.zeros((1, 2)), "settings": (None, 3, {"test": True})}
        store_av(self.path, self.latent, self.signature)

    def test_real_comfy_nested_cpu_roundtrip(self):
        loaded = restore_av(self.path, self.signature, sha256(self.path))
        self.assertIsInstance(loaded["samples"], self.pair)
        for a, b in zip(loaded["samples"].tensors, self.latent["samples"].tensors, strict=True):
            self.assertEqual(a.device.type, "cpu")
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(self.torch.equal(a, b))
        self.assertTrue(self.torch.equal(loaded["noise_mask"], self.latent["noise_mask"]))
        self.assertEqual(loaded["batch_index"], [0])
        self.assertEqual(loaded["settings"], self.latent["settings"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            restore_av(self.path, self.signature, "0" * 64)
        with self.assertRaisesRegex(ValueError, "signature"):
            restore_av(self.path, "{}", sha256(self.path))

    def test_rejects_wrong_shapes_and_nonfinite_tensor(self):
        video, audio = self.latent["samples"].tensors
        self.latent["samples"] = self.pair([video, audio[..., :-1]])
        with self.assertRaisesRegex(ValueError, "audio"):
            store_av(self.root / "bad", self.latent, self.signature)
        self.latent["samples"] = self.pair([video, audio.fill_(float("nan"))])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            store_av(self.root / "bad", self.latent, self.signature)

    def test_manifest_files_and_input_mismatches(self):
        workflow = self.root / "preview/workflow-api.json"
        workflow.parent.mkdir()
        write_json(workflow, self.p1)
        video = self.root / "preview.mp4"
        video.write_bytes(b"preview")
        record = seal(self.root, self.p1, self.inputs)
        self.assertEqual(verify(self.root, self.p1, self.inputs), record)
        with self.assertRaises(ValueError):
            verify(self.root, self.p1, {"first": "changed"})
        with self.assertRaises(ValueError):
            verify(self.root, split_graph(graph(seeds=(102, 102)), self.inputs)[0], self.inputs)
        for item in (workflow, self.root / "manifest.json", self.root / "manifest.sha256", video, self.path):
            with self.subTest(file=item.name):
                raw = item.read_bytes()
                item.write_bytes(raw + b" ")
                if item.name == "manifest.sha256":
                    item.write_text("0" * 64, encoding="ascii")
                with self.assertRaises(Exception):
                    verify(self.root, self.p1, self.inputs)
                item.write_bytes(raw)
        self.assertEqual(verify(self.root, self.p1, self.inputs), record)


    def test_resume_failure_keeps_preview_and_retry_skips_done_without_lock(self):
        folder = self.root / "preview"
        folder.mkdir()
        write_json(folder / "workflow-api.json", self.p1)
        (self.root / "preview.mp4").write_bytes(b"preview")
        record = seal(self.root, self.p1, self.inputs)
        p1, p2 = split_graph(graph(), self.inputs, record["latent_sha256"])
        job = dict(preview=p1, resume=p2, inputs=self.inputs, images={}, pcm=None, preflight={})
        cfg = {**load_config(), "runtime_dir": str(self.root / "isolated")}
        args = parse_args(["--stage", "resume", "--checkpoint-dir", str(self.root),
                           "--first-frame", "first.png", "--prompt-file", "fixture"], cfg)
        lease = Mock()
        lease.acquire.return_value = {"lease_id": "test"}
        lease.release.return_value = True
        factory = Mock(return_value=lease)

        async def success(uri, attempt, options, nodes, marker):
            self.assertNotIn("10", nodes)
            self.assertEqual(sha256(attempt.parent / "input" / FILENAME), record["latent_sha256"])
            raw = attempt.parent / "raw"
            raw.mkdir()
            (raw / "fixture.mp4").write_bytes(b"test-final")
            return {"outputs": {"28": {"images": [{"subfolder": "", "filename": "fixture.mp4"}]}}}

        with ExitStack() as stack:
            stack.enter_context(patch("run_staged_h3.load_gpu_lease_tools",
                                      return_value=(factory, None, lambda _: False, lambda _: {})))
            stack.enter_context(patch("gpu_guard.require_idle"))
            stack.enter_context(patch("run_staged_h3.prepare", return_value=job))
            stack.enter_context(patch("run_staged_h3.gpu_samples"))
            process = stack.enter_context(patch("run_staged_h3.subprocess.Popen")).return_value
            process.poll.return_value = None
            with patch("run_staged_h3.execute", side_effect=RuntimeError("dummy failed")):
                with self.assertRaisesRegex(RuntimeError, "dummy failed"):
                    _render(args, cfg, job)
            lease.release.assert_called_once()
            process.terminate.assert_called_once()
            self.assertFalse(_completed(args, job))
            self.assertEqual(verify(self.root, self.p1, self.inputs), record)
            with patch("run_staged_h3.execute", side_effect=success):
                result = _render(args, cfg, job)
            self.assertTrue(_completed(args, job))
            self.assertEqual(verify(self.root, self.p1, self.inputs), record)
            self.assertIsNone(_render(args, cfg, job))
            self.assertEqual(lease.acquire.call_count, 2)
            self.assertEqual(lease.release.call_count, 2)
            with patch("run_staged_h3.parse_args", return_value=args), patch("run_staged_h3._publish") as review:
                with redirect_stdout(StringIO()):
                    main([])
                review.assert_called_once_with(args, job, result)
                review.reset_mock()
                write_json(self.root / "resume" / "result.json", result)
                with redirect_stdout(StringIO()):
                    main([])
                review.assert_not_called()
            (self.root / "final.mp4").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                _render(args, cfg, job)
            self.assertEqual(lease.acquire.call_count, 2)


if __name__ == "__main__":
    unittest.main()
