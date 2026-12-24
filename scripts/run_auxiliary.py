"""Run isolated DA3/SAM masks or experimental Base H3 control/reference graphs."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
import time
import uuid

import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config_loader import load_config, load_gpu_lease_tools, resolve_repo_path
from gpu_guard import AlreadyComplete, acquire_when_idle
from h3_preflight import preflight, sha256, show_warnings
from optional_models import MODELS, model_path, root_dir, verified_path
from run_two_pass import execute, gpu_samples, write_json


def mask_graph(mode, video, anchor=None, resolution=504):
    nodes = {}

    def add(n, kind, **inputs):
        nodes[str(n)] = dict(class_type=kind, inputs=inputs, _meta={"title": kind})
        return [str(n), 0]

    images = add(2, "GetVideoComponents", video=add(1, "LoadVideo", file=video))
    if mode == "sam":
        if anchor is None:
            raise ValueError("SAM requires a first-frame mask")
        model = add(3, "CheckpointLoaderSimple", ckpt_name=model_path(mode).name)
        mask = add(4, "LoadImageMask", image=anchor, channel="red")
        track = add(5, "SAM3_VideoTrack", images=images, model=model, initial_mask=mask,
                    detection_threshold=0.5, max_objects=1, detect_interval=1)
        result = add(7, "MaskToImage", mask=add(6, "SAM3_TrackToMask", track_data=track, object_indices="0"))
    elif mode == "depth":
        if not 140 <= resolution <= 2520 or resolution % 14:
            raise ValueError("DA3 resolution must be 140..2520 in increments of 14")
        model = add(3, "LoadDA3Model", model_name=model_path(mode).name, weight_dtype="default")
        geometry = add(4, "DA3Inference", da3_model=model, image=images,
                       resolution=resolution, resize_method="upper_bound_resize", mode="mono")
        result = add(7, "DA3Render", da3_geometry=geometry, output="depth",
                     **{"output.normalization": "min_max", "output.apply_sky_clip": False})
    else:
        raise ValueError(mode)
    add(8, "SaveImage", images=result, filename_prefix="frame")
    return nodes


def prepare(args):
    from composite_layers import inspect_video
    sources = [p.resolve(strict=True) for p in args.input]
    names = [f"input{i}{p.suffix.lower()}" for i, p in enumerate(sources)]
    mode = args.mode
    if mode != "reference" and len(names) != 1:
        raise ValueError("Expected one source video")
    if mode != "sam" and args.mask:
        raise ValueError("--mask is the first-frame mask for SAM only")
    if mode in ("depth", "sam"):
        video = inspect_video(sources[0])
        if mode == "sam":
            if not args.mask:
                raise ValueError("Supply --mask with one black/white PNG")
            with Image.open(args.mask) as mask:
                if (mask.format != "PNG" or mask.size != video.size or mask.n_frames != 1 or
                        mask.convert("RGB").getextrema()[0] != (0, 255)):
                    raise ValueError("Use a same-size PNG with white foreground and black background")
            names.append("anchor.png")
            sources.append(args.mask.resolve(strict=True))
        graph = mask_graph(mode, names[0], names[1] if args.mask else None, args.resolution)
        shape = {"frames": video.frames, "size": list(video.size), "fps": str(video.fps)}
    else:
        from h3_variants import variant_graph
        if not args.prompt_file or args.cpu:
            raise ValueError("H3 variants require --prompt-file and GPU mode")
        if mode == "control":
            video = inspect_video(sources[0])
            if video.frames != args.frames or video.fps != 24:
                raise ValueError("Expected one 24 fps control video matching --frames")
        else:
            for path in sources:
                with Image.open(path) as im:
                    if im.n_frames != 1:
                        raise ValueError("References must be individual images")
                    im.verify()
        graph = variant_graph(mode, names, args.prompt_file.read_text(encoding="utf-8-sig").strip(),
                              (args.pass1_width, args.pass1_height), (args.width, args.height),
                              args.frames, (args.seed1, args.seed2), args.denoise)
        plan = preflight(graph, no_knowledge=args.no_knowledge)
        if any(w.startswith("H3_SECTIONS") for w in plan["warnings"]):
            raise ValueError("Use the official three H3 prompt sections")
        show_warnings(plan)
        shape = {"frames": args.frames, "size": [args.width, args.height], "fps": "24"}
    spec = {"workflow": graph, "media": shape, "mode": mode, "cpu": args.cpu,
            "files": {n: sha256(p) for n, p in zip(names, sources)}, "weight_sha256": MODELS[mode][-1]}
    if hasattr(graph, "knowledge_original"):
        spec["knowledge_source"] = graph.knowledge_source_sha
    return spec, dict(zip(names, sources))


def artifacts(run, history, key, ext):
    root = (run / "raw").resolve()
    paths = []
    for group in history["outputs"][key].values():
        if isinstance(group, list):
            for item in group:
                if isinstance(item, dict) and item.get("filename", "").endswith(ext):
                    path = (root / item.get("subfolder", "") / item["filename"]).resolve(strict=True)
                    if not path.is_relative_to(root):
                        raise ValueError("Output outside isolated runtime")
                    paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate output files")
    return paths


def collect(run, history, spec, output, dest):
    media = spec["media"]
    files = {}
    if spec["mode"] in ("sam", "depth"):
        frames = artifacts(run, history, "8", ".png")
        if len(frames) != media["frames"]:
            raise ValueError("Wrong number of masks")
        (output / "masks").mkdir()
        empty = []
        for i, path in enumerate(frames):
            target = output / "masks" / f"{i:06d}.png"
            with Image.open(path) as image:
                if list(image.size) != media["size"]:
                    raise ValueError("Wrong mask dimensions")
                gray = image.convert("L")
                if gray.getextrema()[1] == 0:
                    empty.append(i)
                gray.save(target)
            files[target.relative_to(output).as_posix()] = sha256(target)
        if len(empty) == len(frames):
            raise ValueError("Every output mask is empty")
        return {"files": files, "empty_frames": empty}
    from qa_media import inspect_pair, size
    for key, filename in (("14", "pass1.mp4"), ("28", "pass2.mp4")):
        path, = artifacts(run, history, key, ".mp4")
        shutil.copyfile(path, output / filename)
        files[filename] = sha256(output / filename)
    records = inspect_pair((output / "pass1.mp4", output / "pass2.mp4"), output, expected_frames=media["frames"])
    qa = output / "technical-av-qa.json"
    report = json.loads(qa.read_text(encoding="utf-8"))
    for tag, node, record in zip(("pass1", "pass2"), ("5", "22"), records):
        target = spec["workflow"][node]["inputs"]
        if size(record["ffprobe"]) != (target["width"], target["height"]):
            raise ValueError("H3 output resolution does not match request")
        final = str(dest / (tag + ".mp4"))
        report[tag]["path"] = final
        if "format" in report[tag]["ffprobe"]:
            report[tag]["ffprobe"]["format"]["filename"] = final
    write_json(qa, report)
    return {"files": files}


def complete(dest, spec):
    if not dest.exists():
        return False
    record = json.loads((dest / "result.json").read_text(encoding="utf-8"))
    expected = ({f"masks/{i:06d}.png" for i in range(spec["media"]["frames"])}
                if spec["mode"] in ("depth", "sam") else {"pass1.mp4", "pass2.mp4"})
    saved = record["spec"]
    graph = spec.get("workflow")
    if saved != spec and hasattr(graph, "knowledge_original"):
        # Rebuild the previous request for a completed take, preserving all non-prompt inputs.
        from copy import deepcopy
        spec = deepcopy(spec)
        if "knowledge_source" in saved:
            previous = saved["workflow"]["5"]["inputs"]["prompt"]
        else:
            spec.pop("knowledge_source", None)
            previous = graph.knowledge_original
        spec["workflow"]["5"]["inputs"]["prompt"] = previous
    if saved != spec or set(record["files"]) != expected:
        raise ValueError("Existing output has different inputs, use another output directory")
    for key, digest in record["files"].items():
        file = (dest / key).resolve(strict=True)
        if not file.is_relative_to(dest) or sha256(file) != digest:
            raise ValueError(f"Output changed: {key}")
    return True


def run_graph(args, cfg, spec, sources, dest):
    from summarize_run import summarize
    factory, _, listening, _ = load_gpu_lease_tools(cfg)
    run = resolve_repo_path(cfg["runtime_dir"]) / "auxiliary" / ("run-" + uuid.uuid4().hex)
    run.mkdir(parents=True)
    args.expected_raw = run / "raw"
    (run / "input").mkdir()
    paths = {}
    if args.mode in ("control", "reference"):
        paths = yaml.safe_load(resolve_repo_path(cfg["extra_model_paths"]).read_text(encoding="utf-8-sig"))
    category = Path(MODELS[args.mode][0]).parent.name
    paths["hq_auxiliary"] = {"base_path": str(root_dir()), "is_default": True, category: category}
    extra = run / "models.yaml"
    extra.write_text(yaml.safe_dump(paths), encoding="utf-8")
    write_json(run / "workflow-api.json", spec["workflow"])
    if review := getattr(spec["workflow"], "knowledge_review", None):
        write_json(run / "knowledge-review.json", review)
    write_json(run / "request.json", spec)
    write_json(run / "configuration.json", {"mode": args.mode, "cpu": args.cpu, **spec["media"]})
    for name, source in sources.items():
        shutil.copyfile(source, run / "input" / name)
        if sha256(run / "input" / name) != spec["files"][name]:
            raise ValueError("Source changed while staging")
    lease = None
    if not args.cpu:
        lease = factory("h3_quality", port=args.port, purpose="h3-aux-" + args.mode)
        record = acquire_when_idle(lease, cfg, args.port, complete=lambda: complete(dest, spec))
    elif listening(args.port):
        raise RuntimeError("Isolated CPU service port unavailable")
    proc = monitor = None
    start = time.perf_counter()
    stop = Event()
    marker = {"node": "startup"}
    try:
        if lease:
            write_json(run / "gpu-lease.json", record)
            monitor = Thread(target=gpu_samples, args=(run / "gpu.csv", stop, marker), daemon=True)
            monitor.start()
        launch = [sys.executable, "-B", "-u", str(HERE / "launch_comfy.py"), "--port", str(args.port),
                  "--runtime-dir", str(run), "--extra-model-paths", str(extra)]
        env = os.environ.copy()
        if args.cpu:
            launch.append("--cpu")
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        with (run / "comfy.log").open("wb") as log:
            proc = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            history = asyncio.run(execute(f"http://127.0.0.1:{args.port}", run, args, spec["workflow"], marker))
        elapsed = time.perf_counter() - start
        # The lease also protects output publication from a concurrent waiter.
        result = dict(spec=spec, elapsed_s=round(elapsed, 3), evidence_dir=str(run))
        write_json(run / "result.json", result)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pending = dest.with_name(dest.name + ".partial-" + uuid.uuid4().hex)
        pending.mkdir()
        result.update(collect(run, history, spec, pending, dest))
        result["whole_card_peak_mib"] = summarize(run)["whole_card_peak_mib"]
        write_json(pending / "result.json", result)
        if dest.exists():
            raise FileExistsError(dest)
        pending.rename(dest)
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        stop.set()
        if monitor:
            monitor.join(timeout=8)
        alive = listening(args.port)
        released = lease and not alive and lease.release()
        write_json(run / "shutdown.json", {"port_listening": alive, "lease_released": released})
        if alive or (lease and not released):
            raise RuntimeError(f"Check isolated process and lease: {run}")
    write_json(run / "performance-summary.json", summarize(run))
    return {"out": str(dest), "evidence_dir": str(run), "elapsed_s": result["elapsed_s"]}


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODELS)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--no-knowledge", action="store_true", help="Replay H3 without automatic knowledge direction")
    parser.add_argument("--port", type=int)
    parser.add_argument("--denoise", type=float, default=0.35)
    for opt, default in (("resolution", 504), ("pass1-width", 960), ("pass1-height", 544),
                         ("width", 1440), ("height", 832), ("frames", 124), ("seed1", 2026121301),
                         ("seed2", 2026121302), ("deadline", 5400)):
        parser.add_argument("--" + opt, type=int, default=default)
    args = parser.parse_args()
    if args.port is None:
        args.port = 18196 if args.cpu else int(cfg["ports"]["comfyui"])
    if not 0 < args.port <= 65535 or args.deadline <= 0:
        parser.error("Invalid port or deadline")
    args.recipe = args.mode
    dest = args.out_dir.resolve()
    spec, sources = prepare(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "spec": spec, "weight_present": model_path(args.mode).is_file(),
                          "knowledge_review": getattr(spec["workflow"], "knowledge_review", None)},
                         indent=2, ensure_ascii=False))
        return
    try:
        if complete(dest, spec):
            raise AlreadyComplete()
        verified_path(args.mode)
        print(json.dumps(run_graph(args, cfg, spec, sources, dest), ensure_ascii=False))
    except AlreadyComplete:
        print(json.dumps({"skipped": True, "out": str(dest)}))


if __name__ == "__main__":
    main()
