"""Preview H3 Pass 1, then explicitly resume from its joint audio/video checkpoint."""
from __future__ import annotations

import argparse
import asyncio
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_loader import load_config, load_gpu_lease_tools, resolve_binary, resolve_repo_path
from h3_checkpoint import digest, seal, split_graph, verify
from h3_checkpoint_node import FILENAME, shapes
from h3_checkpoint_server import NODE, model_configs
from h3_preflight import preflight, sha256, show_warnings
from run_two_pass import execute, gpu_samples, write_json
from run_two_pass_fl2va import audio_guide_pcm, build_fl2va_two_pass_graph

SERVER = Path(__file__).with_name("h3_checkpoint_server.py").resolve()


def parse_args(argv, cfg):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["preview", "resume"], required=True)
    for name in ("checkpoint-dir", "first-frame", "prompt-file"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("last-frame", "mid-frame", "audio-guide"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--mid-frame-idx", type=int)
    for key, default in (("pass1-width", 960), ("pass1-height", 544), ("width", 1440),
                         ("height", 832), ("frames", 124), ("seed1", 20261209501),
                         ("seed2", 20261209601), ("deadline", 2400), ("port", int(cfg["ports"]["comfyui"]))):
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--recipe", choices=["turbo", "base"], default="turbo")
    parser.add_argument("--denoise", type=float, default=0.35)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-knowledge", action="store_true", help="Replay without automatic knowledge direction")
    args = parser.parse_args(argv)
    if args.mid_frame_idx is not None and not args.mid_frame:
        parser.error("--mid-frame-idx requires --mid-frame")
    if not (0 < args.port <= 65535 and args.deadline > 0 and 0 <= min(args.seed1, args.seed2)
            and max(args.seed1, args.seed2) < 2**64):
        parser.error("Invalid port, deadline or seed")
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    return args


def _environment(cfg):
    # Include engine code and model mapping. The graph names the weights.
    # This does not read tens of GB from model files on every shot.
    source = Path(cfg["comfyui_root"])
    files = [NODE, source / "comfyui_version.py", source / "comfy" / "nested_tensor.py",
             source / "comfy_extras" / "nodes_minimax_h3.py",
             source / "comfy_extras" / "nodes_custom_sampler.py", *model_configs(cfg)]
    return {str(path.resolve()): sha256(path) for path in files}


def prepare(args, cfg, *, frozen_prompt=None):
    shapes(args.width, args.height, args.frames)
    images = {name: path.resolve(strict=True) for name in ("first", "last", "mid")
              if (path := getattr(args, name + "_frame"))}
    names = {name: name + src.suffix.lower() for name, src in images.items()}
    prompt = args.prompt_file.read_bytes()
    inputs = {"prompt": hashlib.sha256(prompt).hexdigest()}
    pcm = None
    if args.audio_guide:
        inputs["audio"] = sha256(args.audio_guide)
        pcm = audio_guide_pcm(args.audio_guide, args.frames, resolve_binary(cfg["ffmpeg"], "ffmpeg"))
        inputs["audio_pcm"] = hashlib.sha256(pcm).hexdigest()
    graph = build_fl2va_two_pass_graph(
        (args.pass1_width, args.pass1_height), (args.width, args.height), args.frames,
        (args.seed1, args.seed2), prompt.decode("utf-8-sig").strip(), names["first"],
        last_frame_name=names.get("last"), mid_frame_name=names.get("mid"), mid_frame_idx=args.mid_frame_idx,
        recipe=args.recipe, denoise=args.denoise, keep_pass1_mp4=True, audio_guide_name="guide.wav" if pcm else None,
    )
    root = args.checkpoint_dir
    saved = root / "preview" / "workflow-api.json"
    if saved.is_file():
        # Only reuse the actual conditioning text. Rebuild and verify every node, the original
        # prompt bytes, image/audio hashes, environment and preview signature as usual.
        frozen_prompt = json.loads(saved.read_text(encoding="utf-8"))["5"]["inputs"]["prompt"]
    plan = preflight(graph, images, no_knowledge=args.no_knowledge or args.stage == "resume",
                     frozen_prompt=frozen_prompt)
    inputs.update({key: meta["sha256"] for key, meta in plan["images"].items()})
    if not args.dry_run or args.stage == "resume" or resolve_repo_path(cfg["extra_model_paths"]).is_file():
        inputs["environment"] = _environment(cfg)
    preview, resume = split_graph(graph, inputs)
    if args.stage == "resume":
        manifest = verify(root, preview, inputs)
        preview, resume = split_graph(graph, inputs, manifest["latent_sha256"])
    return dict(preview=preview, resume=resume, inputs=inputs, preflight=plan,
                images={names[name]: (src, inputs[name]) for name, src in images.items()}, pcm=pcm)


def _completed(args, job):
    root = args.checkpoint_dir
    stage = root / args.stage
    first = args.stage == "preview"
    output = root / ("preview.mp4" if first else "final.mp4")
    record = stage / "generated.json"
    if not record.is_file():
        reserved = [stage, output]
        if first:
            reserved.extend([root / FILENAME, root / "manifest.json", root / "manifest.sha256"])
        if any(path.exists() for path in reserved):
            raise FileExistsError("Incomplete stage or unrelated files. Refusing to overwrite.")
        return False
    result = json.loads(record.read_text(encoding="utf-8"))
    if (result["workflow_sha256"] != digest(job[args.stage])
            or json.loads((stage / "workflow-api.json").read_text(encoding="utf-8")) != job[args.stage]
            or result["sha256"] != sha256(output)
            or (first and result["latent_sha256"] != sha256(root / FILENAME))):
        raise ValueError("Existing output or staged settings changed. Refusing to overwrite.")
    if first and ((stage / "result.json").exists() or (root / "manifest.sha256").exists()):
        verify(root, job["preview"], job["inputs"])
    return True


def _retain(args, job, source, attempt, elapsed):
    """Publish a durable completion marker before releasing the lease, even if CPU QA later fails."""
    root = args.checkpoint_dir
    stage = root / args.stage
    first = args.stage == "preview"
    output = root / ("preview.mp4" if first else "final.mp4")
    result = dict(elapsed_s=round(elapsed, 3), bytes=source.stat().st_size, workflow_sha256=digest(job[args.stage]),
                  out=str(output), sha256=sha256(source), evidence_dir=str(attempt))
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(attempt / "workflow-api.json", stage / "workflow-api.json")
    _copy(source, output, result["sha256"])
    if first:
        latent = source.parent / FILENAME
        result["latent_sha256"] = sha256(latent)
        _copy(latent, root / FILENAME, result["latent_sha256"])
    write_json(stage / "generated.json", result)
    return result


def _copy(source, destination, expected):
    with source.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if sha256(destination) != expected:
        raise ValueError(f"Changed file during staging: {source}")


def _stage_inputs(args, job, target):
    target.mkdir()
    for name, (path, checksum) in job["images"].items():
        _copy(path, target / name, checksum)
    if job["pcm"]:
        with wave.open(str(target / "guide.wav"), "wb") as handle:
            handle.setparams((2, 2, 32000, 0, "NONE", "not compressed"))
            handle.writeframes(job["pcm"])
    if args.stage == "resume":
        _copy(args.checkpoint_dir / FILENAME, target / FILENAME, job["resume"]["901"]["inputs"]["sha256"])


def _video(entry, stage, raw):
    records = entry["outputs"]["14" if stage == "preview" else "28"]
    files = [(raw / item["subfolder"] / item["filename"]).resolve(strict=True)
             for items in records.values() if isinstance(items, list)
             for item in items if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")]
    if len(files) != 1 or files[0].parent != raw.resolve():
        raise ValueError("Expected exactly one native AV output from this run")
    return files[0]


def _render(args, cfg, job):
    """Launch only after the shared lease is ours. Never stop another service."""
    from gpu_guard import acquire_when_idle, AlreadyComplete
    from summarize_run import summarize

    GpuLease, _, probe_port, status = load_gpu_lease_tools(cfg)
    lease = GpuLease("h3_quality", port=args.port, purpose="minimax-h3-" + args.stage)
    try:
        record = acquire_when_idle(lease, cfg, args.port, complete=lambda: _completed(args, job))
    except AlreadyComplete:
        return None
    runtime = resolve_repo_path(cfg["runtime_dir"]) / "h3-staged" / uuid.uuid4().hex
    attempt = runtime / "evidence"
    marker, stopping, proc, monitor = {"node": "startup"}, Event(), None, None
    started = time.perf_counter()
    try:
        attempt.mkdir(parents=True)
        write_json(attempt / "gpu-lease.json", record)
        # A queue wait may span a prompt edit or a checkpoint replacement.
        current = prepare(args, cfg, frozen_prompt=job["preview"]["5"]["inputs"]["prompt"])
        nodes = job[args.stage]
        if current[args.stage] != nodes:
            raise ValueError("Input changed while waiting for GPU")
        _stage_inputs(args, job, runtime / "input")
        write_json(attempt / "workflow-api.json", nodes)
        write_json(attempt / "preflight.json", job["preflight"])
        write_json(attempt / "configuration.json", {k: str(v) if isinstance(v, Path) else v
                                                     for k, v in vars(args).items()})
        monitor = Thread(target=gpu_samples, args=(attempt / "gpu.csv", stopping, marker), daemon=True)
        monitor.start()
        with (attempt / "comfy.log").open("wb") as log:
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", str(SERVER), "--port", str(args.port), "--runtime-dir", str(runtime)],
                stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            entry = asyncio.run(execute(f"http://127.0.0.1:{args.port}", attempt, args, nodes, marker))
        mp4 = _video(entry, args.stage, runtime / "raw")
        result = _retain(args, job, mp4, attempt, time.perf_counter() - started)
    finally:
        try:
            marker["node"] = "shutdown"
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
        finally:
            stopping.set()
            listening = probe_port(args.port)
            released = not listening and lease.release()
            if monitor and monitor.is_alive():
                monitor.join(timeout=8)
            if attempt.is_dir():
                write_json(attempt / "shutdown.json", dict(port_listening=listening, lease_released=released,
                                                           lease_status=status(lease.lock_path)))
            if not released:
                raise RuntimeError(f"Check server {args.port} and lease before retrying")
    write_json(attempt / "result.json", result)
    summary = summarize(attempt)
    write_json(attempt / "performance-summary.json", summary)
    write_json(args.checkpoint_dir / args.stage / "performance-summary.json", summary)
    return result


def _publish(args, job, result):
    from qa_media import clip_evidence, size, frames_from
    from review_motion import review_motion
    from PIL import Image, ImageDraw

    root = args.checkpoint_dir
    first = args.stage == "preview"
    stage = root / args.stage
    preview = root / "preview.mp4"
    output = preview if first else root / "final.mp4"
    expected = (args.pass1_width, args.pass1_height) if first else (args.width, args.height)
    evidence = clip_evidence(output, tracks=1, expected_frames=args.frames)
    audio = next(s for s in evidence["ffprobe"]["streams"] if s["codec_type"] == "audio")
    if size(evidence["ffprobe"]) != expected or int(audio["sample_rate"]) != 32000:
        raise ValueError("Unexpected native dimensions or audio sample rate")
    write_json(stage / "decode.json", evidence)
    if first:
        marks = sorted({round(i * (args.frames - 1) / 11) for i in range(12)})
        board = Image.new("RGB", (1280, 3 * 214), "#10151f")
        draw = ImageDraw.Draw(board)
        for i, (n, frame) in enumerate(frames_from(preview, marks, (320, 192)).items()):
            x, y = (i % 4) * 320, (i // 4) * 214
            board.paste(frame, (x, y))
            draw.text((x + 5, y + 194), f"P1   F{n}   {n / 24:.3f}s")
        board.save(stage / "preview-contact.png")
        if not (root / "manifest.sha256").exists():
            seal(root, job["preview"], job["inputs"])
        verify(root, job["preview"], job["inputs"])
    else:
        review_motion(output, stage, args.frames, preview)
    write_json(stage / "result.json", result)


def main(argv=None):
    cfg = load_config()
    args = parse_args(argv, cfg)
    job = prepare(args, cfg)
    completed = _completed(args, job)
    if args.dry_run:
        report = dict(dry_run=True, stage=args.stage, completed=completed, preflight=job["preflight"],
                      checkpoint_dir=str(args.checkpoint_dir), preview=job["preview"], resume=job["resume"])
    elif completed:
        report = dict(skipped=True, stage=args.stage, checkpoint_dir=str(args.checkpoint_dir))
        stage = args.checkpoint_dir / args.stage
        if not (stage / "result.json").is_file():
            _publish(args, job, json.loads((stage / "generated.json").read_text(encoding="utf-8")))
            report["recovered_review"] = True
    else:
        show_warnings(job["preflight"])
        report = _render(args, cfg, job)
        if report is None:
            report = dict(skipped=True, stage=args.stage, checkpoint_dir=str(args.checkpoint_dir))
        else:
            _publish(args, job, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
