"""Build optional H3 Base graphs without loading weights or submitting to ComfyUI."""
from __future__ import annotations

from pathlib import Path
import re
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from optional_models import MODELS
from run_two_pass import build_graph


def _check_inputs(mode: str, names: list[str], prompt: str):
    if mode not in ("control", "reference"):
        raise ValueError("H3 mode must be control or reference")
    if not isinstance(names, list) or not names or any(
        not isinstance(name, str) or not name.strip() or re.search(r'[/\\:\x00-\x1f]', name)
        for name in names
    ):
        raise ValueError("Expected flat filenames staged in the ComfyUI input directory")
    if not prompt.strip():
        raise ValueError("Empty H3 prompt")
    # The local tokenizer uses one-based picture labels. Audio and video are
    # never numbered references in these two specific graphs.
    tags = re.findall(r"<\s*(?:picture|video|audio)[^<>]*(?:>|$)", prompt, re.IGNORECASE)
    if mode == "control":
        if len(names) != 1 or Path(names[0]).suffix.lower() != ".mp4":
            raise ValueError("Control mode requires one 24 fps MP4")
        if tags:
            raise ValueError("Control mode does not provide numbered reference inputs")
    else:
        if len(names) > 9 or any(Path(name).suffix.lower() not in {
                ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"} for name in names):
            raise ValueError("Reference mode accepts 1 to 9 still images")
        expected = [f"<Picture {n + 1}>" for n in range(len(names))]
        if set(tags) != set(expected):
            raise ValueError("Reference prompt must use exactly these labels: " + ", ".join(expected))


def variant_graph(mode: str, names: list[str], prompt: str, pass1_size: tuple[int, int],
                  pass2_size: tuple[int, int], frames: int, seeds: tuple[int, int],
                  denoise: float) -> dict:
    """Return the same two native AV outputs as run_two_pass, on nodes 14 and 28."""
    _check_inputs(mode, names, prompt)
    for size in (pass1_size, pass2_size):
        if len(size) != 2 or any(type(d) is not int or d <= 0 or d % 32 for d in size):
            raise ValueError("H3 dimensions must be positive multiples of 32")
    if type(frames) is not int or not 5 <= frames <= 3600 or frames % 17 != 5:
        raise ValueError("H3 length must follow the 17k+5 frame grid")
    if len(seeds) != 2 or any(type(s) is not int or not 0 <= s < 2**64 for s in seeds):
        raise ValueError("Expected two unsigned 64-bit seeds")
    if not 0 < denoise <= 1:
        raise ValueError("H3 second-pass denoise must be in (0, 1]")

    nodes = build_graph(pass1_size, pass2_size, frames, seeds, prompt,
                        recipe="base", denoise=denoise)
    weight = Path(MODELS[mode][0]).name
    if mode == "reference":
        nodes["1"]["inputs"]["unet_name"] = weight
        nodes["1"]["_meta"]["title"] = "Ref2VA Pruned INT8 ConvRot"
        # Keep the base CLIP, prompt, length, size and video VAE. The VAE
        # connects the reference latents to the DiT in addition to Qwen.
        cond = nodes["5"]
        cond["class_type"] = "MiniMaxH3ReferenceToVideo"
        cond["_meta"]["title"] = "H3 image references for both passes"
        cond["inputs"]["ref_image_size"] = "match"
        for idx, name in enumerate(names):
            key = str(60 + idx)
            nodes[key] = {"class_type": "LoadImage", "inputs": {"image": name},
                          "_meta": {"title": f"<Picture {idx + 1}>"}}
            # API v3 TemplatePrefix starts at 0 and uses dotted names.
            cond["inputs"][f"ref_images.ref_image_{idx}"] = [key, 0]
    else:
        nodes["60"] = {"class_type": "LoadVideo", "inputs": {"file": names[0]}}
        nodes["61"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["60", 0]}}
        nodes["62"] = {"class_type": "ModelPatchLoader", "inputs": {"name": weight}}
        nodes["63"] = {
            "class_type": "MiniMaxH3FunControlNetApply",
            "inputs": {"model": ["1", 0], "model_patch": ["62", 0], "vae": ["3", 0],
                       "control_video": ["61", 0], "strength": 1.0,
                       "start_percent": 0.0, "end_percent": 1.0},
            "_meta": {"title": "H3 Fun ControlNet for both passes"},
        }
        # The patch re-encodes the control when the latent shape changes.
        for key in ("6", "9", "24"):
            nodes[key]["inputs"]["model"] = ["63", 0]
    return nodes
