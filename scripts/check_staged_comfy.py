"""CPU-only validation against the locally installed ComfyUI, without a server or model inference."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_loader import REPO_ROOT, load_config, resolve_repo_path
from h3_checkpoint import split_graph
from h3_checkpoint_node import FILENAME, shapes
from h3_checkpoint_server import isolated_args, model_configs
from h3_preflight import sha256
from h3_variants import variant_graph
from optional_models import model_path
from run_two_pass_fl2va import build_fl2va_two_pass_graph


async def check(cfg, work):
    # Select CPU before importing ComfyUI. Limit built-ins to the modules
    # used by these graphs, since no HTTP server is created here.
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    for name in ("TMP", "TEMP", "HF_HOME", "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME"):
        os.environ[name] = str(work)
    source = Path(cfg["comfyui_root"]).resolve()
    sys.path[:0] = [str(source), str(Path(cfg["comfyui_deps"]).resolve())]
    sys.argv = ["main.py", "--cpu", "--disable-all-custom-nodes", "--disable-partner-nodes",
                *isolated_args(cfg, work)]
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy.cli_args import args
    if not args.cpu or not args.disable_all_custom_nodes:
        raise RuntimeError("Expected CPU-only isolated ComfyUI")
    import folder_paths
    import utils.extra_config
    import torch
    from comfy.nested_tensor import NestedTensor
    import nodes
    import execution
    from PIL import Image

    torch.set_num_threads(2)
    for yaml in reversed(model_configs(cfg)):
        utils.extra_config.load_extra_path_config(str(yaml))
    source_dir = Path(folder_paths.get_input_directory())
    out_dir = Path(folder_paths.get_output_directory())
    for path in (source_dir, out_dir):
        if not path.resolve().is_relative_to(work.resolve()):
            raise RuntimeError("ComfyUI sandbox path mismatch")
        path.mkdir(parents=True, exist_ok=True)
    for name in ("first.png", "last.png", "mid.png"):
        Image.new("RGB", (64, 32)).save(source_dir / name)
    with wave.open(str(source_dir / "guide.wav"), "wb") as guide:
        guide.setparams((2, 2, 32000, 0, "NONE", "not compressed"))
        guide.writeframes(bytes(3200))
    await nodes.init_public_apis()
    modules = ["audio", "custom_sampler", "hunyuan", "minimax_h3", "video"]
    if model_path("control").is_file():
        modules.append("model_patch")
    for name in modules:
        module = source / "comfy_extras" / f"nodes_{name}.py"
        if not await nodes.load_custom_node(str(module), module_parent="comfy_extras"):
            raise RuntimeError(f"Missing ComfyUI module {module.name}")
    before = set(nodes.NODE_CLASS_MAPPINGS)
    await nodes.init_external_custom_nodes()
    extra = set(nodes.NODE_CLASS_MAPPINGS) - before
    if extra != {"H3CheckpointLoad", "H3CheckpointSave"}:
        raise RuntimeError(f"Unexpected extension set {extra}")
    graph = build_fl2va_two_pass_graph(
        (64, 32), (96, 64), 22, (1, 2), (REPO_ROOT / "prompts/rainy-car-dialogue-v1.txt").read_text("utf-8"),
        "first.png", "last.png", "mid.png", keep_pass1_mp4=True, audio_guide_name="guide.wav",
    )
    preview, _ = split_graph(graph, {})
    video, audio = [torch.randn(size) for size in shapes(64, 32, 22).values()]
    sample = {"samples": NestedTensor((video.bfloat16(), audio)), "batch_index": [0]}
    writer = nodes.NODE_CLASS_MAPPINGS["H3CheckpointSave"]()
    writer.save(sample, preview["900"]["inputs"]["signature"])
    shutil.copyfile(out_dir / FILENAME, source_dir / FILENAME)
    _, resume = split_graph(graph, {}, sha256(source_dir / FILENAME))
    reader = nodes.NODE_CLASS_MAPPINGS["H3CheckpointLoad"]()
    recovered, = reader.load(**resume["901"]["inputs"])
    if (recovered["batch_index"] != sample["batch_index"] or not all(
            a.dtype == b.dtype and torch.equal(a, b)
            for a, b in zip(sample["samples"].tensors, recovered["samples"].tensors, strict=True))):
        raise RuntimeError("H3 AV round trip failed")

    outputs = {}
    for stage, prompt, expected in (("preview", preview, "14"), ("resume", resume, "28")):
        valid, error, ids, issues = await execution.validate_prompt(stage, prompt, None)
        if not valid or issues or list(ids) != [expected]:
            raise RuntimeError(f"Invalid {stage} graph: {error} {issues} {ids}")
        outputs[stage] = expected
    for mode, category in (("reference", "diffusion_models"), ("control", "model_patches")):
        weight = model_path(mode)
        if not weight.is_file():
            continue
        folder_paths.add_model_folder_path(category, str(weight.parent), is_default=True)
        resolved = folder_paths.get_full_path(category, weight.name)
        if not resolved or Path(resolved).resolve() != weight.resolve():
            raise RuntimeError(f"Wrong weight path for {mode}")
        if mode == "reference":
            refs = ["first.png", "last.png"]
            text = REPO_ROOT / "examples/tidal-reference.txt"
        else:
            refs = ["control.mp4"]
            text = REPO_ROOT / "prompts/rainy-car-dialogue-v1.txt"
            shutil.copyfile(REPO_ROOT / "samples/pass2-latent-refine-native-av.mp4", source_dir / refs[0])
        variant = variant_graph(mode, refs, text.read_text("utf-8"), (960, 544), (1440, 832),
                                124, (1, 2), .35)
        valid, error, ids, issues = await execution.validate_prompt(mode, variant, None)
        if not valid or issues or set(ids) != {"14", "28"}:
            raise RuntimeError(f"Invalid {mode} graph: {error} {issues} {ids}")
        outputs[mode] = sorted(ids)
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected CUDA initialization")
    print(json.dumps(dict(cpu_only=True, extensions=sorted(extra), av_roundtrip=True, output_nodes=outputs)))


def main():
    cfg = load_config()
    if not (Path(cfg["comfyui_root"]) / "comfy_extras/nodes_minimax_h3.py").is_file():
        print("SKIP: local H3 ComfyUI installation not configured")
        return
    parent = resolve_repo_path(cfg["runtime_dir"])
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temp:
        asyncio.run(check(cfg, Path(temp)))


if __name__ == "__main__":
    main()
