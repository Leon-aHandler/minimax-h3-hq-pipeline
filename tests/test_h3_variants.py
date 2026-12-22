"""Graph-only tests. No ComfyUI, model files or GPU are required."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from h3_preflight import preflight
from h3_variants import variant_graph
from optional_models import MODELS


def graph(mode, names, text="", **kwargs):
    prompt = f"integrated_multimodal_description: [Shot 1] {text}\noverall_soundscape: Quiet.\nnon_diegetic_music: None."
    config = dict(pass1_size=(960, 544), pass2_size=(1440, 832), frames=124, seeds=(12, 13), denoise=.35)
    return variant_graph(mode, names, prompt, **{**config, **kwargs})


class VariantTests(unittest.TestCase):
    def test_native_two_pass_model_and_audio(self):
        variants = [graph("reference", ["guide.png"], "Use <Picture 1>."),
                    graph("control", ["guide.mp4"])]
        for nodes in variants:
            self.assertNotIn("LoraLoaderModelOnly", [n["class_type"] for n in nodes.values()])
            self.assertEqual([nodes[k]["inputs"]["steps"] for k in ("9", "24")], [20, 8])
            self.assertEqual([nodes[k]["inputs"]["noise_seed"] for k in ("7", "23")], [12, 13])
            self.assertEqual(preflight(nodes)["sizes"], [(960, 544), (1440, 832)])
            self.assertEqual(nodes["10"]["inputs"]["latent_image"], ["5", 1])
            self.assertEqual(nodes["22"]["inputs"]["samples"], ["10", 0])
            self.assertEqual(nodes["25"]["inputs"]["latent_image"], ["22", 0])
            for sample, dest in (("10", "14"), ("25", "28")):
                self.assertEqual(nodes[sample]["inputs"]["guider"], ["6", 0])
                save = nodes[dest]["inputs"]
                self.assertEqual(save["format"], "mp4")
                mux = nodes[save["video"][0]]["inputs"]
                self.assertEqual(mux["fps"], 24)
                for key in ("audio", "images"):
                    self.assertEqual(nodes[mux[key][0]]["inputs"]["samples"], [sample, 0])

    def test_reference_autogrow_slots_zero_based_and_labels_one_based(self):
        names = [f"pic{i}.png" for i in range(1, 10)]
        text = " ".join(f"<Picture {i}>" for i in range(9, 0, -1)) + " <Picture 1>"
        nodes = graph("reference", names, text)
        self.assertEqual(nodes["1"]["inputs"]["unet_name"], Path(MODELS["reference"][0]).name)
        self.assertEqual(nodes["5"]["class_type"], "MiniMaxH3ReferenceToVideo")
        inputs = nodes["5"]["inputs"]
        self.assertEqual(inputs["ref_image_size"], "match")
        self.assertEqual(inputs["vae"], ["3", 0])
        self.assertEqual(nodes["6"]["inputs"]["conditioning"], ["5", 0])
        for i, name in enumerate(names):
            source, port = inputs[f"ref_images.ref_image_{i}"]
            self.assertEqual(port, 0)
            self.assertEqual(nodes[source]["inputs"]["image"], name)
            self.assertEqual(nodes[source]["_meta"]["title"], f"<Picture {i + 1}>")

    def test_control_patch_applies_to_both_passes(self):
        nodes = graph("control", ["depth.mp4"])
        self.assertIn("fl2va", nodes["1"]["inputs"]["unet_name"])
        self.assertEqual(nodes["5"]["class_type"], "MiniMaxH3ImageToVideo")
        patched = nodes["6"]["inputs"]["model"]
        self.assertEqual(nodes["9"]["inputs"]["model"], patched)
        self.assertEqual(nodes["24"]["inputs"]["model"], patched)
        control = nodes[patched[0]]
        self.assertEqual(control["class_type"], "MiniMaxH3FunControlNetApply")
        inputs = control["inputs"]
        self.assertEqual(inputs["model"], ["1", 0])
        self.assertEqual(inputs["vae"], ["3", 0])
        self.assertEqual(nodes[inputs["model_patch"][0]]["inputs"]["name"], Path(MODELS["control"][0]).name)
        split, index = inputs["control_video"]
        self.assertEqual(index, 0)
        self.assertEqual(nodes[split]["class_type"], "GetVideoComponents")
        load = nodes[nodes[split]["inputs"]["video"][0]]
        self.assertEqual(load["inputs"], {"file": "depth.mp4"})

    def test_reject_malformed_or_unbound_references(self):
        for text in ("", "<Picture 2>", "<Picture 0>", "<picture 1>", "<Picture 01>",
                     "<Picture 1> <Audio 1>", "<Picture 1> <Video 1>", "<Picture 1> <Picture 2>"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "labels"):
                graph("reference", ["a.png"], text)
        for mode, names in (("reference", []), ("reference", ["a.jpg"] * 10),
                            ("reference", ["../a.jpg"]), ("reference", [r"nested\a.jpg"]),
                            ("reference", ["a.mp4"]), ("unknown", ["a.jpg"]),
                            ("control", ["a.png"]), ("control", ["a.mp4", "b.mp4"])):
            with self.subTest(mode=mode, names=names), self.assertRaises(ValueError):
                graph(mode, names, "<Picture 1>")
        for kw in ({"pass1_size": (951, 544)}, {"pass2_size": (1440, 810)}, {"frames": 125},
                   {"denoise": 0}, {"seeds": (12, -1)}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                graph("control", ["depth.mp4"], **kw)
