"""Single, isolated ComfyUI extension for the two-stream H3 sampler output.

No path supplied through the graph is ever opened. Only data, never Python
objects or model code, can cross the checkpoint boundary.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FILENAME = "pass1-av.safetensors"
FORMAT = "minimax-h3-av-v1"


def shapes(width, height, frames):
    if (any(type(x) is not int or not 32 <= x <= 16384 or x % 32 for x in (width, height))
            or type(frames) is not int or not 5 <= frames <= 3600 or (frames - 5) % 17):
        raise ValueError("Invalid H3 canvas or frame count")
    return {"video": [1, 24, 2 + 5 * ((frames - 5) // 17), height // 16, width // 16],
            "audio": [1, 32, 2, round(frames / 24 * 40)]}


def _validate(tensors, signature):
    import torch
    spec = json.loads(signature)
    expected = shapes(spec["width"], spec["height"], spec["frames"])
    for key, shape in expected.items():
        t = tensors[key]
        if list(t.shape) != shape or t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"Invalid H3 {key} tensor, expected {shape} and floating point")
        if not torch.isfinite(t).all().item():
            raise ValueError(f"Non-finite H3 {key} tensor")


def store_av(path: Path, latent: dict, signature: str):
    import torch
    from comfy.nested_tensor import NestedTensor
    from safetensors.torch import save_file

    pair = latent["samples"]
    if not isinstance(pair, NestedTensor) or len(pair.tensors) != 2:
        raise ValueError("H3 requires a NestedTensor containing video and audio")
    video, audio = pair.tensors
    tensors = {"video": video.detach().cpu().contiguous(), "audio": audio.detach().cpu().contiguous()}
    _validate(tensors, signature)

    # Stock H3 only emits 'samples'. Retain e.g. batch_index / noise_mask
    # should a sampler attach them. Never silently drop or coerce other types.
    def pack(value):
        if isinstance(value, torch.Tensor):
            name = f"extra_{len(tensors)}"
            tensors[name] = value.detach().cpu().contiguous().clone()
            return ["tensor", name]
        if isinstance(value, NestedTensor):
            return ["nested", [pack(item) for item in value.tensors]]
        if type(value) in (list, tuple):
            return [type(value).__name__, [pack(item) for item in value]]
        if type(value) is dict and all(type(key) is str for key in value):
            return ["dict", {key: pack(item) for key, item in value.items()}]
        if value is None or type(value) in (int, float, bool, str):
            return ["scalar", value]
        raise ValueError(f"Unsupported latent metadata type {type(value).__name__}")

    extras = pack({k: v for k, v in latent.items() if k != "samples"})
    metadata = {"format": FORMAT, "signature": signature, "extras": json.dumps(extras, allow_nan=False)}
    if path.exists():
        raise FileExistsError(path)
    save_file(tensors, str(path), metadata=metadata)


def restore_av(path: Path, signature: str, expected_sha256: str):
    from comfy.nested_tensor import NestedTensor
    from safetensors import safe_open

    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != expected_sha256:
            raise ValueError("H3 checkpoint SHA-256 mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        header = f.metadata() or {}
        if header.get("format") != FORMAT or header.get("signature") != signature:
            raise ValueError("H3 checkpoint input signature mismatch")
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    _validate(tensors, signature)
    pair = NestedTensor((tensors.pop("video"), tensors.pop("audio")))

    def unpack(item):
        tag, value = item
        if tag == "scalar" and (value is None or type(value) in (str, int, float, bool)):
            return value
        if tag == "tensor":
            return tensors.pop(value)
        if tag == "dict":
            return {k: unpack(v) for k, v in value.items()}
        if tag in ("list", "tuple", "nested"):
            return {"list": list, "tuple": tuple, "nested": NestedTensor}[tag](unpack(v) for v in value)
        raise ValueError("Invalid H3 latent metadata")

    extras = unpack(json.loads(header["extras"]))
    if tensors or not isinstance(extras, dict) or "samples" in extras:
        raise ValueError("Unexpected H3 checkpoint data")
    return {"samples": pair, **extras}


class H3CheckpointSave:
    CATEGORY = "local/h3"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "signature": ("STRING",)}}

    def save(self, samples, signature):
        import folder_paths
        store_av(Path(folder_paths.get_output_directory()) / FILENAME, samples, signature)
        return (samples,)


class H3CheckpointLoad:
    CATEGORY = "local/h3"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"signature": ("STRING",), "sha256": ("STRING",)}}

    def load(self, signature, sha256):
        import folder_paths
        return (restore_av(Path(folder_paths.get_input_directory()) / FILENAME, signature, sha256),)


NODE_CLASS_MAPPINGS = {"H3CheckpointSave": H3CheckpointSave, "H3CheckpointLoad": H3CheckpointLoad}
