"""CPU checks for the H3 shot, before obtaining a GPU lease."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys

from PIL import Image, ImageOps


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shot_warnings(prompt: str, frames: int) -> list[tuple[str, str, str]]:
    """Heuristics only. Do not rewrite timing, text or reference images."""
    warnings = []
    if not 124 <= frames <= 362:
        warnings.append((
            "H3_DURATION_RANGE",
            f"{frames} 帧在本机 H3 节点标注的约 124–362 帧训练范围外。",
            "短镜可对照 124 帧版本。裁切时保留关键动作、对白和必要的尾帧。",
        ))
    scene = prompt.casefold().split("overall_soundscape:")[0]
    scale_lock = re.search(
        r"\b(?:same|exact|constant|unchanged|fixed)\b[^.!?\n]{0,55}\b(?:scale|size)\b"
        r"|(?:保持|锁定).{0,10}(?:景别|主体大小|画面占比)", scene,
    )
    moving = re.search(
        r"\b(?:dolly|crane|zoom|pull|push)[ -](?:in|out|back|forward|closer|away)\b"
        r"|\b(?:craning higher|widening into|recedes? quickly|pushes forward)\b|拉远|推近|推镜|升空", scene,
    )
    if scale_lock and moving:
        warnings.append((
            "H3_SCALE_MOTION_CONFLICT",
            "运镜可能改变主体占比，但提示词同时锁定了大小。",
            "锁定人物身份、服装与光向，允许占比随运镜变化。检查首尾图是否符合起止景别。",
        ))
    return warnings


def _direct(nodes, *, no_knowledge, frozen_prompt):
    """Finalize both conditioning passes once. Never serialize local evidence into the graph."""
    first = nodes["5"]["inputs"]
    second = nodes.get("31", {}).get("inputs", {})
    if "prompt" in second and second["prompt"] != first["prompt"]:
        raise ValueError("H3 conditioning prompts differ between passes")
    if hasattr(nodes, "knowledge_final"):
        if nodes.knowledge_final != first["prompt"]:
            raise ValueError("H3 prompt changed after preflight. Rebuild the graph.")
        return nodes.knowledge_review
    if frozen_prompt is not None:
        # A sealed preview already has a final prompt, even if the library has since changed.
        prompt, review = frozen_prompt, None
    elif no_knowledge or not hasattr(nodes, "knowledge_request"):
        return None
    else:
        from kb_workflow import h3_create
        prompt, review = h3_create(nodes)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing compiled H3 prompt")
    if hasattr(nodes, "knowledge_request"):
        nodes.knowledge_original = first["prompt"]
        nodes.knowledge_final = prompt
        nodes.knowledge_review = review
    first["prompt"] = prompt
    if "prompt" in second:
        second["prompt"] = prompt
    return review


def preflight(nodes: dict, images: dict[str, Path | None] | None = None, *,
              no_knowledge: bool = False, frozen_prompt: str | None = None) -> dict:
    first = nodes["5"]["inputs"]
    second = nodes["22"]["inputs"]
    schedule = nodes["24"]["inputs"]
    steps, denoise = schedule["steps"], schedule["denoise"]
    if not 0 < denoise <= 1:
        raise ValueError("--denoise must be in (0, 1]")
    if not 1 <= steps <= 10000 or not 1 <= nodes["9"]["inputs"]["steps"] <= 10000:
        raise ValueError("Sampling steps must be in 1..10000")
    prompt, frames = first["prompt"], first["length"]
    if not prompt.strip():
        raise ValueError("Empty H3 prompt")
    review = _direct(nodes, no_knowledge=no_knowledge, frozen_prompt=frozen_prompt)
    prompt = first["prompt"]
    sizes = [(v["width"], v["height"]) for v in (first, second)]
    warnings = [f"{code} {msg} {fix}" for code, msg, fix in shot_warnings(prompt, frames)]
    if any(tag + ":" not in prompt for tag in (
        "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music",
    )):
        warnings.append("H3_SECTIONS 请核对三段式提示词。")
    # ComfyUI BasicScheduler creates int(steps / denoise) sigmas, then
    # retains the last 'steps' intervals. This is not a pixel noise percentage.
    plan = {
        "frames": frames,
        "sizes": sizes,
        "pass2_steps": steps,
        "denoise": denoise,
        "pass2_schedule_total_steps": int(steps / denoise),
        "images": {},
        "warnings": warnings,
    }
    meta = nodes["5"].get("_meta", {})
    for key in ("film_review", "performance_review"):
        if meta.get(key):
            plan[key] = meta[key]
    if review is not None:
        plan["knowledge_review"] = review
        warnings.extend(f"{check['code']} {check['message']}" for check in review.get("checks", [])
                        if check["status"] == "warn")
    if not images:
        return plan
    seen = {}
    for role, path in images.items():
        if path is None:
            continue
        digest = sha256(path)
        with Image.open(path) as source:
            w, h = ImageOps.exif_transpose(source).size
            if getattr(source, "n_frames", 1) > 1:
                warnings.append(f"H3_MULTI_FRAME {role} 包含多帧，请核对引导时长。")
        plan["images"][role] = {"size": [w, h], "sha256": digest, "file": str(path)}
        if digest in seen:
            warnings.append(f"H3_DUPLICATE {role} 与 {seen[digest]} 是同一份图像，确认是否需要保持静止或循环。")
        seen[digest] = role
        mismatch = max(max(w * y / (h * x), h * x / (w * y)) - 1 for x, y in sizes)
        if mismatch > 0.03:
            method = "拉伸" if role == "first" else "居中裁切"
            warnings.append(f"H3_ASPECT {role} {w}×{h} 与采样画幅偏差最高 {mismatch:.1%}，H3 会{method}。")
    return plan


def show_warnings(plan: dict):
    for warning in plan["warnings"]:
        print(f"[H3] {warning}", file=sys.stderr, flush=True)
