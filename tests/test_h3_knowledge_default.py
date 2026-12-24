"""Offline tests for prompt compilation, checkpoint replay and completed H3 takes."""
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

from gpu_guard import OutputReceipt
from h3_checkpoint import split_graph
from h3_preflight import preflight, sha256
from h3_variants import variant_graph
import kb_workflow
import run_auxiliary
import run_staged_h3 as staged
import run_two_pass as h3
from run_two_pass_fl2va import build_fl2va_two_pass_graph


DIMS = ((960, 544), (1440, 832), 124, (1, 2))
SCENE = ("integrated_multimodal_description: [Shot 1] The carpenter reaches for a key.\n"
         "overall_soundscape: Workshop ambience.\nnon_diegetic_music: None.")
FINAL = SCENE.replace("a key.", "a key. Keep both hands visible.")
REVIEW = {"items": [{"evidence": ["PRIVATE NOTE"]}],
          "checks": [{"status": "warn", "code": "CHECK_HANDS", "message": "Check the hold."}]}


class H3Defaults(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        factory = patch.object(kb_workflow, "h3_create", return_value=(FINAL, REVIEW))
        self.create = factory.start()
        self.addCleanup(factory.stop)

    def test_default_directs_both_passes_once_without_metadata(self):
        graph = build_fl2va_two_pass_graph(*DIMS, SCENE, "first.png", "last.png", keep_pass1_mp4=True)
        self.assertIs(graph.knowledge_request, True)
        plan = preflight(graph)
        self.assertEqual(plan, preflight(graph))
        self.create.assert_called_once()
        self.assertIn("CHECK_HANDS Check the hold.", plan["warnings"])
        self.assertEqual(plan["knowledge_review"], REVIEW)
        self.assertNotIn("PRIVATE NOTE", json.dumps(graph))
        preview, resume = split_graph(graph, {})
        self.assertEqual(preview["5"]["inputs"]["prompt"], FINAL)
        self.assertEqual(resume["31"]["inputs"]["prompt"], FINAL)
        graph["31"]["inputs"]["prompt"] = SCENE
        with self.assertRaisesRegex(ValueError, "prompts differ"):
            preflight(graph)

    def test_frozen_copies_disabled_and_replay_do_not_search(self):
        for name in ("rainy-car-dialogue-v1", "rainy-car-dialogue-v2-timed", "silver-wind-jp-cg"):
            prompt = (ROOT / "prompts" / f"{name}.txt").read_text("utf-8-sig").replace("\n", "\r\n")
            frozen = h3.build_graph(*DIMS, prompt)
            self.assertNotIn("knowledge_review", preflight(frozen))
            self.assertEqual(frozen["5"]["inputs"]["prompt"], prompt)
        disabled = h3.build_graph(*DIMS, "@knowledge false\n" + SCENE)
        self.assertNotIn("knowledge_review", preflight(disabled))
        self.assertEqual(disabled["5"]["inputs"]["prompt"], SCENE)
        self.assertNotIn("knowledge_review", preflight(json.loads(json.dumps(disabled))))
        self.create.assert_not_called()
        preflight(h3.build_graph(*DIMS, "@knowledge true\n" + prompt))
        self.create.assert_called_once()

    def test_cli_dry_run_exposes_final_prompt_and_opt_out(self):
        path = self.root / "shot.txt"
        path.write_text(SCENE, encoding="utf-8")
        for extra, expected in [([], FINAL), (["--no-knowledge"], SCENE)]:
            argv = ["run_two_pass.py", "--dry-run", "--prompt-file", str(path), *extra]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as output:
                h3.main()
            self.assertEqual(json.loads(output.getvalue())["final_prompt"], expected)
        self.create.assert_called_once()

    def test_checkpoint_reuses_compiled_prompt_but_detects_changed_source(self):
        image, prompt = self.root / "guide.png", self.root / "prompt.txt"
        Image.new("RGB", (32, 32)).save(image)
        prompt.write_text(SCENE, encoding="utf8")
        cfg = {"ports": {"comfyui": 8196}, "extra_model_paths": str(self.root / "no-models")}
        args = staged.parse_args(["--dry-run", "--stage", "preview", "--checkpoint-dir", str(self.root),
                                  "--first-frame", str(image), "--prompt-file", str(prompt)], cfg)
        first = staged.prepare(args, cfg)
        saved = self.root / "preview" / "workflow-api.json"
        saved.parent.mkdir()
        h3.write_json(saved, first["preview"])
        self.create.side_effect = AssertionError("must not reread the knowledge base")
        self.assertEqual(staged.prepare(args, cfg)["preview"], first["preview"])
        args.stage = "resume"
        with patch.object(staged, "_environment", return_value={}), \
                patch.object(staged, "verify", return_value={"latent_sha256": "0" * 64}):
            self.assertEqual(staged.prepare(args, cfg)["resume"]["31"]["inputs"]["prompt"], FINAL)
        args.stage = "preview"
        prompt.write_text(SCENE.replace("key", "hammer"), encoding="utf8")
        changed = staged.prepare(args, cfg)
        self.assertNotEqual(changed["preview"]["900"], first["preview"]["900"])

    def test_receipts_match_original_intent_and_verified_output_only(self):
        out = self.root / "take.mp4"
        out.write_bytes(b"fixture")

        def receipt(scene=SCENE, guide="first-digest", seed=1, disable=False):
            graph = build_fl2va_two_pass_graph(*DIMS[:3], (seed, 2), scene, "first.png")
            preflight(graph, no_knowledge=disable)
            return OutputReceipt(self.root, [out], graph, {"first.png": guide})

        receipt(disable=True).save({"take": "legacy"})
        self.assertTrue(receipt().complete())
        saved = receipt()
        saved.save({"take": "new"})
        # Even if a compiler produced identical output, the changed source needs a new take.
        with self.assertRaises(FileExistsError):
            receipt(scene=SCENE + " Cut.").complete()
        self.create.return_value = (FINAL.replace("hands", "arms"), REVIEW)
        self.assertTrue(receipt().complete())
        for invalid in (receipt(guide="new-image"), receipt(seed=8), receipt(scene=SCENE + " Cut.")):
            with self.assertRaises(FileExistsError):
                invalid.complete()
        record = json.loads(saved.path.read_text("utf8"))
        record["knowledge"]["prompt"] += " Changed."
        h3.write_json(saved.path, record)
        with self.assertRaises(FileExistsError):
            receipt().complete()
        saved.save({"take": "new"})
        out.write_bytes(b"truncated")
        with self.assertRaises(FileExistsError):
            receipt().complete()

    def test_auxiliary_retry_preserves_knowledge_direction_and_source_checks(self):
        def make(source):
            graph = variant_graph("control", ["guide.mp4"], source, *DIMS, .35)
            preflight(graph)
            return {"mode": "control", "workflow": graph, "knowledge_source": graph.knowledge_source_sha}
        spec = make(SCENE)
        files = {}
        for name in ("pass1.mp4", "pass2.mp4"):
            (self.root / name).write_bytes(b"fixture")
            files[name] = sha256(self.root / name)
        h3.write_json(self.root / "result.json", {"spec": spec, "files": files})
        self.create.return_value = (FINAL.replace("hands", "arms"), REVIEW)
        self.assertTrue(run_auxiliary.complete(self.root, make(SCENE)))
        with self.assertRaises(ValueError):
            run_auxiliary.complete(self.root, make(SCENE + " Cut."))


if __name__ == "__main__":
    unittest.main()
