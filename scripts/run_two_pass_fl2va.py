"""Run MiniMax H3 two-pass 3D latent upscale FL2VA (first frame + optional last frame & mid guide) locally."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
import time

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, load_gpu_lease_tools, resolve_repo_path
from run_two_pass import build_graph as build_base_graph, execute, gpu_samples, write_json

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def build_fl2va_two_pass_graph(
    pass1_size: tuple[int, int],
    pass2_size: tuple[int, int],
    frames: int,
    seeds: tuple[int, int],
    prompt_text: str,
    first_frame_name: str,
    last_frame_name: str | None = None,
    mid_frame_name: str | None = None,
    mid_frame_idx: int = 62,
    recipe: str = "turbo",
    denoise: float = 0.35,
    pass1_steps: int | None = None,
    pass2_steps: int | None = None,
    keep_pass1_mp4: bool = False,
) -> dict[str, dict]:
    """Build verified ComfyUI 0.46.0 two-pass FL2VA graph anchoring first_frame (+ optional last_frame & mid guide) in BOTH Pass 1 and Pass 2."""
    nodes = build_base_graph(
        pass1_size, pass2_size, frames, seeds, prompt_text,
        recipe=recipe, denoise=denoise, pass1_steps=pass1_steps, pass2_steps=pass2_steps,
    )
    if not keep_pass1_mp4:
        for nid in ("11", "12", "13", "14"):
            nodes.pop(nid, None)

    nodes["30"] = {
        "class_type": "LoadImage",
        "inputs": {"image": first_frame_name},
        "_meta": {"title": f"First frame ({first_frame_name})"},
    }
    pass1 = nodes["5"]
    pass1["inputs"]["first_frame"] = ["30", 0]
    pass1["_meta"]["title"] = f"Pass 1 FL2VA conditioning at {pass1_size[0]}x{pass1_size[1]}"

    if last_frame_name:
        nodes["33"] = {
            "class_type": "LoadImage",
            "inputs": {"image": last_frame_name},
            "_meta": {"title": f"Last frame ({last_frame_name})"},
        }
        pass1["inputs"]["last_frame"] = ["33", 0]

    p1_cond = ["5", 0]
    if mid_frame_name:
        nodes["34"] = {
            "class_type": "LoadImage",
            "inputs": {"image": mid_frame_name},
            "_meta": {"title": f"Mid guide frame ({mid_frame_name})"},
        }
        nodes["35"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": p1_cond,
                "vae": ["3", 0],
                "latent": ["5", 1],
                "image": ["34", 0],
                "frame_idx": mid_frame_idx,
            },
            "_meta": {"title": f"Pass 1 mid guide @ F{mid_frame_idx}"},
        }
        p1_cond = ["35", 0]
    nodes["6"]["inputs"]["conditioning"] = p1_cond

    # Pass 2 conditioning re-anchors first_frame (+ last_frame + mid_frame) natively at 1440x832!
    nodes["31"] = {
        "class_type": "MiniMaxH3ImageToVideo",
        "inputs": {**pass1["inputs"], "width": pass2_size[0], "height": pass2_size[1]},
        "_meta": {"title": f"Pass 2 FL2VA conditioning at {pass2_size[0]}x{pass2_size[1]}"},
    }
    p2_cond = ["31", 0]
    if mid_frame_name:
        nodes["36"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": p2_cond,
                "vae": ["3", 0],
                "latent": ["31", 1],
                "image": ["34", 0],
                "frame_idx": mid_frame_idx,
            },
            "_meta": {"title": f"Pass 2 mid guide @ F{mid_frame_idx}"},
        }
        p2_cond = ["36", 0]

    nodes["32"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": nodes["6"]["inputs"]["model"], "conditioning": p2_cond},
        "_meta": {"title": "Pass 2 positive conditioning / CFG1"},
    }
    nodes["25"]["inputs"]["guider"] = ["32", 0]
    return nodes


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-frame", type=Path, required=True)
    parser.add_argument("--last-frame", type=Path, default=None, help="Optional end keyframe for FL2VA camera/blocking control")
    parser.add_argument("--mid-frame", type=Path, default=None, help="Optional intermediate keyframe via MiniMaxH3AddGuide")
    parser.add_argument("--mid-frame-idx", type=int, default=62)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output MP4 path for Pass 2 native AV video")
    parser.add_argument("--pass1-width", type=int, default=960)
    parser.add_argument("--pass1-height", type=int, default=544)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument("--seed1", type=int, default=20261209501)
    parser.add_argument("--seed2", type=int, default=20261209601)
    parser.add_argument("--denoise", type=float, default=0.35)
    parser.add_argument("--recipe", choices=("turbo", "base"), default="turbo")
    parser.add_argument("--port", type=int, default=int(cfg["ports"]["comfyui"]))
    parser.add_argument("--deadline", type=int, default=2400)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for dim_name, dim_val in (
        ("pass1_width", args.pass1_width), ("pass1_height", args.pass1_height),
        ("width", args.width), ("height", args.height),
    ):
        if dim_val % 32:
            parser.error(f"{dim_name} ({dim_val}) must be a multiple of 32")
    if args.frames < 5 or (args.frames - 5) % 17 != 0:
        parser.error(f"frames ({args.frames}) must follow MiniMax H3 17k+5 grid")

    prompt_text = args.prompt_file.resolve(strict=True).read_text(encoding="utf-8-sig").strip()
    first_src = args.first_frame.resolve(strict=True)
    last_src = args.last_frame.resolve(strict=True) if args.last_frame else None
    mid_src = args.mid_frame.resolve(strict=True) if args.mid_frame else None

    nodes = build_fl2va_two_pass_graph(
        pass1_size=(args.pass1_width, args.pass1_height),
        pass2_size=(args.width, args.height),
        frames=args.frames,
        seeds=(args.seed1, args.seed2),
        prompt_text=prompt_text,
        first_frame_name=first_src.name,
        last_frame_name=last_src.name if last_src else None,
        mid_frame_name=mid_src.name if mid_src else None,
        mid_frame_idx=args.mid_frame_idx,
        recipe=args.recipe,
        denoise=args.denoise,
    )

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "mode": "FL2VA (first+last)" if last_src else "I2VA (first only)",
            "has_mid_guide": mid_src is not None,
            "nodes": len(nodes),
            "first_frame": str(first_src),
            "last_frame": str(last_src) if last_src else None,
            "out": str(args.out.resolve()),
        }, ensure_ascii=False, indent=2))
        return

    runtime_dir = resolve_repo_path(cfg["runtime_dir"]) / "fl2va"
    input_dir = runtime_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for src in (first_src, last_src, mid_src):
        if src is not None:
            shutil.copyfile(src, input_dir / src.name)

    attempt = runtime_dir / ("run-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    attempt.mkdir(parents=True, exist_ok=True)
    write_json(attempt / "workflow-api.json", nodes)

    GpuLease, check_queue, probe_port, status = load_gpu_lease_tools(cfg)
    marker = {"node": "startup"}
    stopping = Event()
    monitor = Thread(target=gpu_samples, daemon=True, args=(attempt / "gpu.csv", stopping, marker))
    lease = GpuLease("h3_quality", port=args.port, purpose="minimax-h3-fl2va")
    uri = f"http://127.0.0.1:{args.port}"
    proc = None
    t0 = time.perf_counter()

    monitor.start()
    try:
        for port in (8192, 8194, 8195, args.port):
            if probe_port(port) and (port == args.port or check_queue(f"http://127.0.0.1:{port}")["busy"]):
                raise RuntimeError(f"ComfyUI port {port} is unavailable")
        write_json(attempt / "gpu-lease.json", lease.acquire())
        with (attempt / "comfy.log").open("wb") as logs:
            proc = subprocess.Popen(
                [
                    sys.executable, "-B", "-u", str(SCRIPT_DIR / "launch_comfy.py"),
                    "--port", str(args.port),
                    "--runtime-dir", str(runtime_dir),
                ],
                stdout=logs, stderr=subprocess.STDOUT, creationflags=FLAGS,
            )
            entry = asyncio.run(execute(uri, attempt, args, nodes, marker))

        artifacts = [
            item
            for items in entry["outputs"]["28"].values()
            if isinstance(items, list)
            for item in items
            if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")
        ]
        if len(artifacts) != 1:
            raise RuntimeError(f"Expected 1 Pass 2 MP4, got {artifacts}")
        source = runtime_dir / "raw" / artifacts[0]["subfolder"] / artifacts[0]["filename"]
        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out_path)
        elapsed = round(time.perf_counter() - t0, 2)
        result = {"out": str(out_path), "bytes": out_path.stat().st_size, "elapsed_s": elapsed, "evidence_dir": str(attempt)}
        write_json(attempt / "result.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        marker["node"] = "shutdown"
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        listen = probe_port(args.port)
        released = lease.release() if getattr(lease, "lease", None) is not None and not listen else False
        write_json(attempt / "shutdown.json", {
            "port_listening": listen,
            "lease_released": released,
            "lease_status": status(lease.lock_path),
        })
        stopping.set()
        monitor.join(timeout=8)


if __name__ == "__main__":
    main()
