"""Deterministic graph splitting and data-only checks for staged MiniMax H3."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from h3_checkpoint_node import FILENAME, FORMAT, shapes
from h3_preflight import sha256
from run_two_pass import write_json


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(canonical(data).encode("utf-8")).hexdigest()


def _dependencies(nodes, output):
    reachable = set()

    def visit(key):
        if key in reachable:
            return
        reachable.add(key)
        for value in nodes[key]["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                visit(value[0])

    visit(output)
    return {key: node for key, node in nodes.items() if key in reachable}


def split_graph(nodes: dict, inputs: dict, latent_sha256: str | None = None):
    """Keep original node IDs for event timing. Only seed2 and denoise may change."""
    full = deepcopy(nodes)
    if "31" not in full or full["22"]["inputs"]["samples"] != ["10", 0]:
        raise ValueError("Expected a two-pass H3 image-conditioned graph")
    if "900" in full or "901" in full:
        raise ValueError("Checkpoint node ID collision")
    spec = full["5"]["inputs"]
    shapes(spec["width"], spec["height"], spec["length"])
    frozen = deepcopy(full)
    del frozen["23"]["inputs"]["noise_seed"], frozen["24"]["inputs"]["denoise"]
    signature = canonical(dict(width=spec["width"], height=spec["height"], frames=spec["length"],
                               workflow=digest(frozen), inputs=digest(inputs)))
    preview = deepcopy(_dependencies(full, "14"))
    preview["900"] = {"class_type": "H3CheckpointSave", "_meta": {"title": "Save joint H3 latent"},
                      "inputs": {"samples": ["10", 0], "signature": signature}}
    for key in ("11", "12"):
        preview[key]["inputs"]["samples"] = ["900", 0]

    full["901"] = {"class_type": "H3CheckpointLoad", "_meta": {"title": "Restore joint H3 latent"},
                   "inputs": {"signature": signature, "sha256": latent_sha256 or "<preview SHA-256>"}}
    full["22"]["inputs"]["samples"] = ["901", 0]
    resume = _dependencies(full, "28")
    if "10" in resume or "25" in preview or "901" not in resume or "32" not in resume:
        raise ValueError("Unexpected dependency across checkpoint boundary")
    return preview, resume


def _inspect(path, signature):
    # Inspect shapes without importing torch or creating a GPU context in the controller.
    from safetensors import safe_open

    params = json.loads(signature)
    expected = shapes(params["width"], params["height"], params["frames"])
    with safe_open(str(path), framework="numpy") as data:
        meta = data.metadata() or {}
        if meta.get("format") != FORMAT or meta.get("signature") != signature or "extras" not in meta:
            raise ValueError("H3 checkpoint signature does not match this preview")
        for name, shape in expected.items():
            value = data.get_slice(name)
            if value.get_shape() != shape or value.get_dtype() not in {"F32", "F16", "BF16"}:
                raise ValueError(f"Invalid H3 {name} stream")


def _record(root, graph, inputs):
    workflow = root / "preview" / "workflow-api.json"
    if json.loads(workflow.read_text(encoding="utf-8")) != graph:
        raise ValueError("Preview workflow changed. Check inputs, recipe, seed1 and engine.")
    _inspect(root / FILENAME, graph["900"]["inputs"]["signature"])
    return dict(format=FORMAT, workflow_sha256=sha256(workflow), inputs=inputs,
                latent_sha256=sha256(root / FILENAME), preview_sha256=sha256(root / "preview.mp4"))


def seal(root: Path, preview: dict, inputs: dict):
    manifest = root / "manifest.json"
    checksum = root / "manifest.sha256"
    if manifest.exists() or checksum.exists():
        raise FileExistsError("Refusing to overwrite a checkpoint")
    record = _record(root, preview, inputs)
    write_json(manifest, record)
    with checksum.open("x", encoding="ascii") as f:
        f.write(sha256(manifest) + "\n")
    return record


def verify(root: Path, preview: dict, inputs: dict):
    manifest = root / "manifest.json"
    checksum = root / "manifest.sha256"
    if not manifest.is_file() or not checksum.is_file():
        raise ValueError("Missing or unfinished preview. Run --stage preview first.")
    if sha256(manifest) != checksum.read_text(encoding="ascii").strip():
        raise ValueError("Manifest SHA-256 mismatch")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record != _record(root, preview, inputs):
        raise ValueError("Checkpoint files or guidance changed")
    return record
