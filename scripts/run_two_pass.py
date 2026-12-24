"""Run the verified MiniMax H3 two-pass 3D latent upscale pipeline locally."""
from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time
import uuid

import aiohttp

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import REPO_ROOT, load_config, load_gpu_lease_tools, resolve_repo_path
from dialogue_direction import h3_prompt
from film_school import h3_direction
from kb_workflow import LocalGraph, h3_request
from h3_preflight import preflight, show_warnings
from gpu_guard import AlreadyComplete, OutputReceipt, acquire_when_idle, copy_new

UPSCALE_MODEL = "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
TURBO8_LORA = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
OUTPUTS = {
    "14": "pass1-turbo8-native-av.mp4",
    "28": "pass2-latent-refine-native-av.mp4",
}

# Match the published prompts by content, including copies under new filenames.
# Newly authored prompts placed in prompts/ still get the normal defaults.
FROZEN_PROMPTS = {
    "59441cb09da76b97631464644a08af9d1f01d9d42d07d028fb1b1cc01d58462d",  # rainy-car-dialogue-v1
    "a56e5892cfcc958fa82b5bc158c1e03dfd519e51b5a83fdb1682e6c0b7931d9e",  # rainy-car-dialogue-v2-timed
    "dd6a1c662de04509db33b6f53fd14f58df652dcfe870b2337912d44cb5abbd12",  # silver-wind-jp-cg
}


def write_json(path: Path, data: object):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def build_graph(
    pass1_size: tuple[int, int],
    pass2_size: tuple[int, int],
    frames: int,
    seeds: tuple[int, int],
    prompt_text: str,
    recipe: str = "turbo",
    denoise: float = 0.35,
    pass1_steps: int | None = None,
    pass2_steps: int | None = None,
) -> dict[str, dict]:
    source = prompt_text.removeprefix("\ufeff").replace("\r\n", "\n").strip()
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    prompt_text, request = h3_request(prompt_text)
    if request is None:
        request = source_sha not in FROZEN_PROMPTS
    nodes: dict[str, dict] = {}
    if request is not False:
        nodes = LocalGraph()
        nodes.knowledge_request = request
        nodes.knowledge_source_sha = source_sha

    def add(node_id: int, kind: str, title: str, **inputs):
        nodes[str(node_id)] = {"class_type": kind, "inputs": inputs, "_meta": {"title": title}}
        return [str(node_id), 0]

    steps1 = pass1_steps if pass1_steps is not None else (8 if recipe == "turbo" else 20)
    steps2 = pass2_steps if pass2_steps is not None else (4 if recipe == "turbo" else 8)

    model = add(
        1, "UNETLoader", "FL2VA Pruned INT8 ConvRot",
        unet_name="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        weight_dtype="default",
    )
    if recipe == "turbo":
        model = add(
            20, "LoraLoaderModelOnly", "LightX2V 8-step LoRA x1.0",
            model=model, lora_name=TURBO8_LORA, strength_model=1.0,
        )
    clip = add(
        2, "CLIPLoader", "Qwen3-VL 32B NVFP4",
        clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        type="minimax", device="default",
    )
    video_vae = add(
        3, "VAELoader", "H3 video VAE",
        vae_name="minimax_h3_video_vae_int8_convrot.safetensors",
    )
    audio_vae = add(
        4, "VAELoader", "H3 stereo audio VAE",
        vae_name="minimax_h3_audio_vae_fp32.safetensors",
    )
    prompt_text, film_sheet = h3_direction(prompt_text)
    prompt_text, listening_sheet = h3_prompt(prompt_text)
    cond = add(
        5, "MiniMaxH3ImageToVideo", "Original text-only T2VA, no input images",
        clip=clip, vae=video_vae,
        width=pass1_size[0], height=pass1_size[1], length=frames,
        prompt=prompt_text,
    )
    if film_sheet:
        nodes["5"]["_meta"]["film_review"] = film_sheet
    if listening_sheet:
        nodes["5"]["_meta"]["performance_review"] = listening_sheet
    guider = add(6, "BasicGuider", "Shared positive conditioning / CFG1", model=model, conditioning=cond)
    sampler = add(8, "KSamplerSelect", "RES multistep", sampler_name="res_multistep")
    noise1 = add(7, "RandomNoise", "First sampling seed", noise_seed=seeds[0])
    sigmas1 = add(9, "BasicScheduler", "Pass 1 schedule", model=model, scheduler="simple", steps=steps1, denoise=1.0)
    latent1 = add(
        10, "SamplerCustomAdvanced", "Pass 1: joint audio/video denoise",
        noise=noise1, guider=guider, sampler=sampler, sigmas=sigmas1, latent_image=["5", 1],
    )

    def save_branch(numbers: tuple[int, int, int, int], latent, prefix: str, tiled: bool):
        dec_v, dec_a, pack, out = numbers
        tile_args = {"tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8} if tiled else {}
        frames_out = add(
            dec_v, "VAEDecodeTiled" if tiled else "VAEDecode", f"{prefix} video decode",
            samples=latent, vae=video_vae, **tile_args,
        )
        audio_out = add(dec_a, "VAEDecodeAudio", f"{prefix} stereo audio decode", samples=latent, vae=audio_vae)
        av = add(
            pack, "CreateVideo", f"{prefix} native AV at 24 fps",
            images=frames_out, audio=audio_out, fps=24.0,
            bit_depth=8, color_space="sRGB", chroma_subsampling="420", codec="none",
        )
        add(
            out, "SaveVideo", f"{prefix} original MP4",
            video=av, filename_prefix=prefix, format="mp4",
            **{"format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 15},
        )

    save_branch((11, 12, 13, 14), latent1, "pass1", tiled=False)

    upscaler = add(21, "LatentUpscaleModelLoader", "H3 learned 3D conv fp16", model_name=UPSCALE_MODEL)
    latent_large = add(
        22, "MiniMaxH3LatentUpscaleWithModel",
        f"3D latent to {pass2_size[0]}x{pass2_size[1]} / audio passed through",
        model=upscaler, samples=latent1, width=pass2_size[0], height=pass2_size[1],
    )
    noise2 = add(23, "RandomNoise", "Independent second sampling seed", noise_seed=seeds[1])
    sigmas2 = add(
        24, "BasicScheduler", "Pass 2 schedule: low noise",
        model=model, scheduler="simple", steps=steps2, denoise=denoise,
    )
    latent2 = add(
        25, "SamplerCustomAdvanced", "Pass 2: joint AV refinement",
        noise=noise2, guider=guider, sampler=sampler, sigmas=sigmas2, latent_image=latent_large,
    )
    save_branch((26, 27, 29, 28), latent2, "pass2", tiled=True)
    return nodes


def gpu_samples(target: Path, stop: Event, marker: dict[str, str]):
    command = [
        "nvidia-smi",
        "--query-gpu=timestamp,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with target.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["local_time", "monotonic_s", "node", "name", "total_mib", "used_mib", "gpu_pct"])
        while not stop.is_set():
            try:
                mark = time.perf_counter()
                line = subprocess.check_output(command, text=True, timeout=5, creationflags=creationflags)
                _, name, total, used, busy = (item.strip() for item in next(csv.reader(line.splitlines())))
                writer.writerow([
                    datetime.now().astimezone().isoformat(timespec="milliseconds"),
                    mark, marker["node"], name, total, used, busy,
                ])
                fp.flush()
            except (OSError, subprocess.SubprocessError, ValueError, StopIteration):
                pass
            stop.wait(0.7)


def verify_service(stats: dict, expected_raw: Path):
    """Refuse to post a graph to an unrelated service that won the port race."""
    argv = stats.get("system", {}).get("argv", [])
    if not isinstance(argv, list) or argv.count("--output-directory") != 1:
        raise RuntimeError("Cannot identify ComfyUI output directory")
    pos = argv.index("--output-directory") + 1
    if pos >= len(argv) or Path(argv[pos]).resolve() != expected_raw.resolve():
        raise RuntimeError("Another ComfyUI service is using this port")


async def execute(uri: str, attempt: Path, args: argparse.Namespace, nodes: dict, marker: dict[str, str]):
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
        for _ in range(90):
            try:
                async with client.get(uri + "/system_stats") as response:
                    response.raise_for_status()
                    stats = await response.json()
                    verify_service(stats, getattr(args, "expected_raw", attempt.parent / "raw"))
                    write_json(attempt / "system-stats.json", stats)
                    break
            except (aiohttp.ClientError, TimeoutError):
                await asyncio.sleep(1)
        else:
            raise RuntimeError("ComfyUI startup did not become ready")

        kinds = sorted({node["class_type"] for node in nodes.values()})
        schemas = {}
        for kind in kinds:
            async with client.get(f"{uri}/object_info/{kind}") as response:
                response.raise_for_status()
                schemas[kind] = (await response.json())[kind]
        write_json(attempt / "node-schemas.json", schemas)
        if "LatentUpscaleModelLoader" in schemas:
            choices = schemas["LatentUpscaleModelLoader"]["input"]["required"]["model_name"][1]["options"]
            if UPSCALE_MODEL not in choices:
                raise RuntimeError(f"Latent upscaler not listed at startup: {choices}")

        client_id = str(uuid.uuid4())
        async with client.ws_connect(uri + f"/ws?clientId={client_id}") as socket:
            payload = {"prompt": nodes, "client_id": client_id}
            write_json(attempt / "submitted-api.json", payload)
            async with client.post(uri + "/prompt", json=payload) as response:
                receipt = await response.json()
                write_json(attempt / "submission.json", receipt)
                response.raise_for_status()
            prompt_id = receipt["prompt_id"]
            kind = args.recipe
            if kind not in ("sam", "depth"):
                kind = f"{args.pass1_width}x{args.pass1_height} -> {args.width}x{args.height}, {kind}"
            print(f"Submitted {prompt_id} ({kind})", flush=True)

            event_path = attempt / "events.jsonl"
            stage_begin = time.perf_counter()
            with event_path.open("w", encoding="utf-8", buffering=1) as stream:
                finished = False
                while not finished:
                    remaining = args.deadline - (time.perf_counter() - stage_begin)
                    if remaining <= 0:
                        raise TimeoutError(f"Deadline reached for submitted prompt {prompt_id}")
                    try:
                        message = await socket.receive(timeout=min(15, remaining))
                    except TimeoutError:
                        async with client.get(uri + f"/history/{prompt_id}") as response:
                            if (await response.json()).get(prompt_id):
                                break
                        if time.perf_counter() - stage_begin > args.deadline:
                            raise TimeoutError(f"Deadline reached for submitted prompt {prompt_id}")
                        continue
                    if message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
                    if message.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(message.data)
                    data = event.get("data") or {}
                    if data.get("prompt_id") != prompt_id:
                        continue
                    stamp = time.perf_counter()
                    name = event.get("type")
                    if name in {
                        "execution_start", "execution_success", "execution_error",
                        "execution_interrupted", "execution_cached", "executing", "executed", "progress",
                    }:
                        stream.write(json.dumps({"monotonic_s": stamp, "event": name, "data": data}, ensure_ascii=False) + "\n")
                    if name == "executing":
                        node_key = data.get("node")
                        marker["node"] = node_key or ""
                        if node_key is not None:
                            node = nodes[node_key]
                            title = node.get("_meta", {}).get("title", node["class_type"])
                            print(f"{stamp - stage_begin:7.2f}s  {node_key:>2}  {title}", flush=True)
                    if name in {"execution_success", "execution_error", "execution_interrupted"}:
                        finished = True

            for _ in range(20):
                async with client.get(uri + f"/history/{prompt_id}") as response:
                    entry = (await response.json()).get(prompt_id)
                if entry is not None:
                    break
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError(f"Execution state could not be reconciled for {prompt_id}")
            write_json(attempt / "history.json", entry)
            if not entry.get("status", {}).get("completed"):
                events = entry.get("status", {}).get("messages", [])
                failure = [
                    data.get("exception_message", event)
                    for event, data in events
                    if event in {"execution_error", "execution_interrupted"}
                ]
                raise RuntimeError(f"ComfyUI job {prompt_id} incomplete: {failure}")
            return entry


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pass1-width", type=int, default=960)
    parser.add_argument("--pass1-height", type=int, default=544)
    parser.add_argument("--width", type=int, default=1440, help="Pass 2 target width (multiple of 32)")
    parser.add_argument("--height", type=int, default=832, help="Pass 2 target height (multiple of 32)")
    parser.add_argument("--frames", type=int, default=124, help="H3 frame grid 17k+5 (124 = 5.17s @ 24fps)")
    parser.add_argument("--seed1", type=int, default=2026120601)
    parser.add_argument("--seed2", type=int, default=2026120602)
    parser.add_argument("--denoise", type=float, default=0.35)
    parser.add_argument("--pass1-steps", type=int, default=None)
    parser.add_argument("--pass2-steps", type=int, default=None)
    parser.add_argument("--prompt-file", type=Path, default=REPO_ROOT / "prompts" / "rainy-car-dialogue-v1.txt")
    parser.add_argument("--no-knowledge", action="store_true", help="Replay without automatic knowledge direction")
    parser.add_argument("--recipe", choices=("turbo", "base"), default="turbo")
    parser.add_argument("--port", type=int, default=int(cfg["ports"]["comfyui"]))
    parser.add_argument("--pytorch-attention", action="store_true")
    parser.add_argument("--deadline", type=int, default=2700)
    parser.add_argument("--publish", action="store_true", help="Copy final pass1/pass2 MP4s into exports_dir")
    parser.add_argument("--dry-run", action="store_true", help="Validate args and write workflow JSON without launching GPU")
    args = parser.parse_args()

    for dim_name, dim_val in (
        ("pass1_width", args.pass1_width),
        ("pass1_height", args.pass1_height),
        ("width", args.width),
        ("height", args.height),
    ):
        if dim_val < 32 or dim_val % 32:
            parser.error(f"{dim_name} ({dim_val}) must be a positive multiple of 32")
    if not 5 <= args.frames <= 3600 or (args.frames - 5) % 17 != 0:
        parser.error(f"frames ({args.frames}) must follow MiniMax H3 17k+5 grid (e.g. 124, 141, 158)")

    prompt_path = resolve_repo_path(args.prompt_file)
    prompt_text = prompt_path.read_text(encoding="utf-8-sig").strip()
    nodes = build_graph(
        pass1_size=(args.pass1_width, args.pass1_height),
        pass2_size=(args.width, args.height),
        frames=args.frames,
        seeds=(args.seed1, args.seed2),
        prompt_text=prompt_text,
        recipe=args.recipe,
        denoise=args.denoise,
        pass1_steps=args.pass1_steps,
        pass2_steps=args.pass2_steps,
    )

    try:
        plan = preflight(nodes, no_knowledge=args.no_knowledge)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({"dry_run": True, "nodes": len(nodes), "prompt_file": str(prompt_path),
                          "final_prompt": nodes["5"]["inputs"]["prompt"], "preflight": plan},
                         ensure_ascii=False, indent=2))
        return

    show_warnings(plan)
    runtime_dir = resolve_repo_path(cfg["runtime_dir"])
    exports_dir = resolve_repo_path(cfg["exports_dir"])
    runtime_dir.mkdir(parents=True, exist_ok=True)
    attempt = runtime_dir / ("run-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    attempt.mkdir()
    write_json(attempt / "workflow-api.json", nodes)
    write_json(attempt / "preflight.json", plan)
    write_json(attempt / "configuration.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})

    GpuLease, _, probe_port, status = load_gpu_lease_tools(cfg)
    marker = {"node": "startup"}
    stopping = Event()
    monitor = Thread(target=gpu_samples, daemon=True, args=(attempt / "gpu.csv", stopping, marker))
    lease = GpuLease("h3_quality", port=args.port, purpose="minimax-h3-hq-pipeline")
    proc = None
    uri = f"http://127.0.0.1:{args.port}"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    target = exports_dir if args.publish else attempt / "candidates"
    receipt = OutputReceipt(runtime_dir, [target / name for name in OUTPUTS.values()], nodes,
                            attention=args.pytorch_attention)
    try:
        acquired = acquire_when_idle(lease, cfg, args.port, complete=receipt.complete)
    except AlreadyComplete:
        print(json.dumps({"skipped": True, **receipt.result}, ensure_ascii=False))
        return
    started = time.perf_counter()
    try:
        write_json(attempt / "gpu-lease.json", acquired)
        monitor.start()
        launch_options = ["--port", str(args.port), "--runtime-dir", str(runtime_dir)]
        if args.pytorch_attention:
            launch_options.append("--pytorch-attention")
        with (attempt / "comfy.log").open("wb") as logs:
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", str(SCRIPT_DIR / "launch_comfy.py"), *launch_options],
                stdout=logs, stderr=subprocess.STDOUT, creationflags=creationflags,
            )
            write_json(attempt / "service.json", {"pid": proc.pid, "port": args.port})
            entry = asyncio.run(execute(uri, attempt, args, nodes, marker))

        exports = {}
        target.mkdir(parents=True, exist_ok=True)
        for node_id, canonical in OUTPUTS.items():
            artifacts = [
                item
                for items in entry["outputs"][node_id].values()
                if isinstance(items, list)
                for item in items
                if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")
            ]
            if len(artifacts) != 1:
                raise RuntimeError(f"Expected a single MP4 at node {node_id}: {artifacts}")
            item = artifacts[0]
            source = runtime_dir / "raw" / item["subfolder"] / item["filename"]
            full_path = target / canonical
            copy_new(source, full_path, runtime_dir / "raw")
            exports[node_id] = {"original": str(source), "copy": str(full_path), "bytes": full_path.stat().st_size}
        write_json(attempt / "exports.json", exports)
        write_json(attempt / "result.json", {"elapsed_s": round(time.perf_counter() - started, 3),
                                           "evidence_dir": str(attempt)})
        receipt.save(exports)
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
        released = not listen and lease.release()
        write_json(
            attempt / "shutdown.json",
            {
                "pid": proc.pid if proc else None,
                "process_exit": proc.poll() if proc else None,
                "port_listening": listen,
                "lease_released": released,
                "lease_status": status(lease.lock_path),
            },
        )
        stopping.set()
        if monitor.ident is not None:
            monitor.join(timeout=8)
        if not released:
            raise RuntimeError(f"Check GPU lease and port {args.port}: {attempt}")
    print(json.dumps(exports, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
