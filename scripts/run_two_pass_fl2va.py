"""Run local MiniMax H3 two-pass FL2VA with optional last frame, mid-frame and audio guides."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
import time
import uuid
import wave

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, load_gpu_lease_tools, resolve_binary, resolve_repo_path
from h3_preflight import preflight, sha256, show_warnings
from gpu_guard import AlreadyComplete, OutputReceipt, acquire_when_idle, copy_new
from run_two_pass import build_graph as build_base_graph, execute, gpu_samples, write_json

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def finish_motion(result, frames):
    """A completed GPU render may still need its independent CPU review."""
    from review_motion import review_motion
    from summarize_run import summarize
    attempt = Path(result["evidence_dir"])
    report = attempt / "motion.json"
    if not (attempt / "performance-summary.json").is_file():
        write_json(attempt / "performance-summary.json", summarize(attempt))
    if report.is_file() and (attempt / "motion-contact.png").is_file():
        motion = json.loads(report.read_text(encoding="utf-8"))
    else:
        motion = review_motion(Path(result["out"]), attempt, frames, Path(result["pass1_out"]))
    result.update(motion_report=str(report), motion_cues=motion["cues"])
    write_json(attempt / "result.json", result)


def mid_index(frames: int, index: int | None, has_last: bool) -> int:
    index = frames // 2 if index is None else index
    if not -frames <= index < frames:
        raise ValueError("--mid-frame-idx is outside the shot")
    if index % frames == 0 or (has_last and index % frames == frames - 1):
        raise ValueError("--mid-frame-idx overlaps another image guide")
    return index


def audio_guide_pcm(source: Path, frames: int, ffmpeg: Path) -> bytes:
    """Prepare a frame-zero, 32 kHz stereo guide. The delivered soundtrack is muxed separately."""
    # H3 uses round(frames / 24 * 40) temporal slots. Comfy's generic VAE
    # center-crops incomplete 800-sample blocks, so align the tail ourselves.
    slots = round(frames / 24 * 40)
    run = subprocess.run(
        [str(ffmpeg), "-nostdin", "-v", "error", "-xerror", "-i", str(source),
         "-map", "0:a:0", "-vn", "-t", f"{frames / 24:.9f}", "-ac", "2", "-ar", "32000",
         "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"],
        capture_output=True, creationflags=FLAGS, timeout=120,
    )
    if run.returncode or not run.stdout:
        raise ValueError(f"Cannot decode guide {source}: {run.stderr.decode('utf-8', 'replace').strip()}")
    block = 800 * 2 * 2  # samples per channel x channels x bytes per sample
    # Preserve intentional partial guides. Only pad the final block, never stretch audio.
    nbytes = min(slots, (len(run.stdout) + block - 1) // block) * block
    return run.stdout[:nbytes].ljust(nbytes, b"\0")


def build_fl2va_two_pass_graph(
    pass1_size: tuple[int, int],
    pass2_size: tuple[int, int],
    frames: int,
    seeds: tuple[int, int],
    prompt_text: str,
    first_frame_name: str,
    last_frame_name: str | None = None,
    mid_frame_name: str | None = None,
    mid_frame_idx: int | None = None,
    recipe: str = "turbo",
    denoise: float = 0.35,
    pass1_steps: int | None = None,
    pass2_steps: int | None = None,
    keep_pass1_mp4: bool = False,
    audio_guide_name: str | None = None,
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
        mid_frame_idx = mid_index(frames, mid_frame_idx, bool(last_frame_name))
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
    # Re-encode the image guides at the requested second-pass resolution.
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

    if audio_guide_name:
        nodes["37"] = {
            "class_type": "LoadAudio",
            "inputs": {"audio": audio_guide_name},
            "_meta": {"title": "Shot audio guide"},
        }
        for number, nid, positive, latent_node in ((1, "38", p1_cond, "5"), (2, "39", p2_cond, "31")):
            nodes[nid] = {
                "class_type": "MiniMaxH3AddGuide",
                "inputs": {
                    "positive": positive, "latent": [latent_node, 1], "frame_idx": 0,
                    "audio_vae": ["4", 0], "audio": ["37", 0],
                },
                "_meta": {"title": f"Pass {number} audio guide @ F0"},
            }
        p1_cond, p2_cond = ["38", 0], ["39", 0]
    nodes["6"]["inputs"]["conditioning"] = p1_cond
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
    parser.add_argument("--mid-frame-idx", type=int, help="Zero-based, defaults to the middle of the shot")
    parser.add_argument("--audio-guide", type=Path, help="Shot audio starting at frame zero, used as conditioning in both passes. Does not replace the generated soundtrack.")
    parser.add_argument("--keep-pass1-mp4", action="store_true", help="Also save <out-stem>.pass1.mp4 alongside the final MP4")
    parser.add_argument("--review-motion", action="store_true", help="Keep Pass 1 and generate a CPU motion report and aligned contact sheet after GPU shutdown")
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--no-knowledge", action="store_true", help="Replay without automatic knowledge direction")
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
        if dim_val < 32 or dim_val % 32:
            parser.error(f"{dim_name} ({dim_val}) must be a positive multiple of 32")
    if not 5 <= args.frames <= 3600 or (args.frames - 5) % 17 != 0:
        parser.error(f"frames ({args.frames}) must follow MiniMax H3 17k+5 grid, range 5..3600")
    if args.mid_frame_idx is not None and not args.mid_frame:
        parser.error("--mid-frame-idx requires --mid-frame")
    if args.mid_frame:
        try:
            args.mid_frame_idx = mid_index(args.frames, args.mid_frame_idx, bool(args.last_frame))
        except ValueError as exc:
            parser.error(str(exc))
    if args.review_motion:
        args.keep_pass1_mp4 = True

    prompt_text = args.prompt_file.resolve(strict=True).read_text(encoding="utf-8-sig").strip()
    first_src = args.first_frame.resolve(strict=True)
    last_src = args.last_frame.resolve(strict=True) if args.last_frame else None
    mid_src = args.mid_frame.resolve(strict=True) if args.mid_frame else None
    audio_src = args.audio_guide.resolve(strict=True) if args.audio_guide else None
    pcm = audio_guide_pcm(audio_src, args.frames, resolve_binary(cfg["ffmpeg"], "ffmpeg")) if audio_src else None
    # LoadImage/LoadAudio resolve flat basenames in a shared ComfyUI input directory.
    # Namespace by attempt AND by role so equal basenames cannot overwrite one another.
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + uuid.uuid4().hex[:8]
    images = {"first": first_src, "last": last_src, "mid": mid_src}
    staged = {role: f"{run_id}-{role}{src.suffix.lower()}" for role, src in images.items() if src}
    audio_name = f"{run_id}-audio.wav" if pcm else None
    out_path = args.out.resolve()
    pass1_path = out_path.with_suffix(".pass1.mp4") if args.keep_pass1_mp4 else None

    nodes = build_fl2va_two_pass_graph(
        pass1_size=(args.pass1_width, args.pass1_height),
        pass2_size=(args.width, args.height),
        frames=args.frames,
        seeds=(args.seed1, args.seed2),
        prompt_text=prompt_text,
        first_frame_name=staged["first"],
        last_frame_name=staged.get("last"),
        mid_frame_name=staged.get("mid"),
        mid_frame_idx=args.mid_frame_idx,
        recipe=args.recipe,
        denoise=args.denoise,
        keep_pass1_mp4=args.keep_pass1_mp4,
        audio_guide_name=audio_name,
    )

    try:
        plan = preflight(nodes, images, no_knowledge=args.no_knowledge)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "mode": "FL2VA (first+last)" if last_src else "I2VA (first only)",
            "has_mid_guide": mid_src is not None,
            "mid_frame_idx": args.mid_frame_idx if mid_src else None,
            "preflight": plan,
            "final_prompt": nodes["5"]["inputs"]["prompt"],
            "review_motion": args.review_motion,
            "audio_guide": str(audio_src) if audio_src else None,
            "audio_guide_slots": len(pcm) // 3200 if pcm else 0,
            "target_audio_slots": round(args.frames / 24 * 40),
            "pass1_out": str(pass1_path) if pass1_path else None,
            "nodes": len(nodes),
            "first_frame": str(first_src),
            "last_frame": str(last_src) if last_src else None,
            "out": str(args.out.resolve()),
        }, ensure_ascii=False, indent=2))
        return

    show_warnings(plan)
    runtime_dir = resolve_repo_path(cfg["runtime_dir"]) / "fl2va"
    input_dir = runtime_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    attempt = runtime_dir / ("run-" + run_id)
    attempt.mkdir()
    write_json(attempt / "workflow-api.json", nodes)
    write_json(attempt / "preflight.json", plan)
    write_json(attempt / "configuration.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})

    GpuLease, _, probe_port, status = load_gpu_lease_tools(cfg)
    marker = {"node": "startup"}
    stopping = Event()
    monitor = Thread(target=gpu_samples, daemon=True, args=(attempt / "gpu.csv", stopping, marker))
    lease = GpuLease("h3_quality", port=args.port, purpose="minimax-h3-fl2va")
    uri = f"http://127.0.0.1:{args.port}"
    proc = None
    identities = {name: plan["images"][role]["sha256"] for role, name in staged.items()}
    if audio_name:
        identities[audio_name] = hashlib.sha256(pcm).hexdigest()
    receipt = OutputReceipt(runtime_dir, [out_path, pass1_path], nodes, identities)
    try:
        acquired = acquire_when_idle(lease, cfg, args.port, complete=receipt.complete)
    except AlreadyComplete:
        if args.review_motion:
            finish_motion(receipt.result, args.frames)
        print(json.dumps({"skipped": True, **receipt.result}, ensure_ascii=False))
        return
    t0 = time.perf_counter()
    try:
        write_json(attempt / "gpu-lease.json", acquired)
        monitor.start()
        for role, name in staged.items():
            shutil.copyfile(images[role], input_dir / name)
            if sha256(input_dir / name) != plan["images"][role]["sha256"]:
                raise RuntimeError(f"{role} frame changed after preflight")
        if audio_name:
            with wave.open(str(input_dir / audio_name), "wb") as wav:
                wav.setparams((2, 2, 32000, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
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

        out_path.parent.mkdir(parents=True, exist_ok=True)
        for node_id, destination in (("14", pass1_path), ("28", out_path)):
            if destination is None:
                continue
            artifacts = [
                item
                for items in entry["outputs"][node_id].values()
                if isinstance(items, list)
                for item in items
                if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")
            ]
            if len(artifacts) != 1:
                raise RuntimeError(f"Expected 1 MP4 at node {node_id}, got {artifacts}")
            source = runtime_dir / "raw" / artifacts[0]["subfolder"] / artifacts[0]["filename"]
            copy_new(source, destination, runtime_dir / "raw")
        elapsed = round(time.perf_counter() - t0, 2)
        result = {"out": str(out_path), "bytes": out_path.stat().st_size, "elapsed_s": elapsed, "evidence_dir": str(attempt)}
        if pass1_path:
            result["pass1_out"] = str(pass1_path)
        if pcm:
            result["audio_guide_slots"] = len(pcm) // 3200
        write_json(attempt / "result.json", result)
        receipt.save(result)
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
        if monitor.ident is not None:
            monitor.join(timeout=8)
        if not released:
            raise RuntimeError(f"Check GPU lease and port {args.port}: {attempt}")
    if args.review_motion:
        finish_motion(result, args.frames)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
