"""Convert Blender 3D whitebox previs PNG(s) + character reference portraits into photorealistic 1440x832 keyframes via Flux2-Klein 4B FP8 in ComfyUI 0.46.0."""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

import aiohttp
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, load_gpu_lease_tools, resolve_repo_path
from gpu_guard import AlreadyComplete, acquire_when_idle
from h3_preflight import sha256
from run_two_pass import verify_service

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
WIDTH, HEIGHT = 1440, 832


def write_json(path: Path, data: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_flux2_previs_graph(
    prompt: str,
    seed: int,
    ref_filenames: list[str],
    prefix: str,
    width: int = WIDTH,
    height: int = HEIGHT,
    steps: int = 4,
    whitebox_megapixels: float = 1.2,
) -> dict[str, dict]:
    """Build native ComfyUI 0.46.0 Flux2-Klein graph with Ref 1 = Blender whitebox layout lock + Ref 2..N = actor portraits."""
    nodes: dict[str, dict] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"},
            "_meta": {"title": "Flux2 Klein 4B FP8"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "qwen_3_4b_fp4_flux2.safetensors", "type": "flux2", "device": "default"},
            "_meta": {"title": "Qwen3 4B Flux2 CLIP"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "flux2-vae.safetensors"},
            "_meta": {"title": "Flux2 VAE"},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": prompt},
            "_meta": {"title": "Positive Prompt"},
        },
        "5": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["4", 0]},
            "_meta": {"title": "Zero Negative"},
        },
        "7": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": seed},
            "_meta": {"title": "Noise Seed"},
        },
        "8": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler"},
            "_meta": {"title": "Euler"},
        },
        "9": {
            "class_type": "Flux2Scheduler",
            "inputs": {"steps": steps, "width": width, "height": height},
            "_meta": {"title": f"Flux2 {steps}-step Scheduler"},
        },
        "10": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
            "_meta": {"title": f"Empty Flux2 {width}x{height}"},
        },
    }

    pos_ref = ["4", 0]
    neg_ref = ["5", 0]
    for idx, fname in enumerate(ref_filenames):
        base = 20 + idx * 10
        mp = whitebox_megapixels if idx == 0 else 1.0
        nodes[str(base)] = {
            "class_type": "LoadImage",
            "inputs": {"image": fname},
            "_meta": {"title": f"Ref {idx + 1}: {fname}"},
        }
        nodes[str(base + 1)] = {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": [str(base), 0],
                "upscale_method": "lanczos",
                "megapixels": mp,
                "resolution_steps": 16,
            },
            "_meta": {"title": f"Scale Ref {idx + 1}"},
        }
        nodes[str(base + 2)] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": [str(base + 1), 0], "vae": ["3", 0]},
            "_meta": {"title": f"Encode Ref {idx + 1}"},
        }
        nodes[str(base + 3)] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": pos_ref, "latent": [str(base + 2), 0]},
            "_meta": {"title": f"Pos RefLatent {idx + 1}"},
        }
        nodes[str(base + 4)] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": neg_ref, "latent": [str(base + 2), 0]},
            "_meta": {"title": f"Neg RefLatent {idx + 1}"},
        }
        pos_ref = [str(base + 3), 0]
        neg_ref = [str(base + 4), 0]

    nodes["6"] = {
        "class_type": "CFGGuider",
        "inputs": {"model": ["1", 0], "positive": pos_ref, "negative": neg_ref, "cfg": 1.0},
        "_meta": {"title": "CFG 1.0 Guider"},
    }
    nodes["11"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["7", 0],
            "guider": ["6", 0],
            "sampler": ["8", 0],
            "sigmas": ["9", 0],
            "latent_image": ["10", 0],
        },
        "_meta": {"title": "Flux2 Sample"},
    }
    nodes["12"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
        "_meta": {"title": "Flux2 Decode"},
    }
    nodes["13"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["12", 0], "filename_prefix": prefix},
        "_meta": {"title": "Save PNG"},
    }
    return nodes


async def submit_and_wait(client: aiohttp.ClientSession, uri: str, nodes: dict, deadline: int = 300) -> dict:
    client_id = str(uuid.uuid4())
    async with client.ws_connect(f"{uri}/ws?clientId={client_id}") as ws:
        async with client.post(f"{uri}/prompt", json={"prompt": nodes, "client_id": client_id}) as resp:
            receipt = await resp.json()
            if resp.status >= 400:
                raise RuntimeError(f"ComfyUI rejected prompt ({resp.status}): {receipt}")
        prompt_id = receipt["prompt_id"]
        start = time.perf_counter()
        while True:
            try:
                msg = await ws.receive(timeout=10)
            except TimeoutError:
                async with client.get(f"{uri}/history/{prompt_id}") as hresp:
                    hist = (await hresp.json()).get(prompt_id)
                    if hist:
                        return hist
                if time.perf_counter() - start > deadline:
                    raise TimeoutError(f"Timed out waiting for {prompt_id}")
                continue
            if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                break
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            event = json.loads(msg.data)
            data = event.get("data") or {}
            if data.get("prompt_id") != prompt_id:
                continue
            if event.get("type") in {"execution_success", "execution_error", "execution_interrupted"}:
                break
        for _ in range(20):
            async with client.get(f"{uri}/history/{prompt_id}") as hresp:
                hist = (await hresp.json()).get(prompt_id)
                if hist:
                    if not hist.get("status", {}).get("completed"):
                        raise RuntimeError(f"Flux2 job {prompt_id} failed: {hist.get('status')}")
                    return hist
            await asyncio.sleep(0.3)
        raise RuntimeError(f"No history returned for {prompt_id}")


def prepare_jobs(jobs, width, height, steps):
    """Pin the input bytes before queueing. A receipt belongs to a single candidate."""
    seen = set()
    prepared = []
    if not jobs:
        raise ValueError("Empty Flux batch")
    for job in jobs:
        output = Path(job["out"]).resolve()
        if output in seen:
            raise ValueError(f"Duplicate candidate output: {output}")
        seen.add(output)
        if not re.fullmatch(r"[\w.-]+", job["name"]) or job["name"] in (".", ".."):
            raise ValueError("Expected a filename-safe candidate name")
        paths = [Path(p).resolve(strict=True) for p in (job["whitebox"], *job.get("refs", []))]
        request = {"name": job["name"], "seed": int(job["seed"]), "prompt": job["prompt"],
                   "size": [width, height], "steps": steps, "inputs": [sha256(p) for p in paths]}
        prepared.append(dict(job, out=str(output), _paths=paths, _request=request))
    return prepared


def receipt_path(out: Path) -> Path:
    return out.with_suffix(out.suffix + ".flux.json")


def candidate_complete(job):
    out = Path(job["out"])
    path = receipt_path(out)
    if not path.exists():
        if out.exists():
            raise FileExistsError(f"Unverified candidate already exists: {out}")
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["request"] != job["_request"]:
        raise ValueError(f"Different Flux input for {out}. Use a fresh output path.")
    if not out.exists():
        return False
    if record["sha256"] != sha256(out):
        raise ValueError(f"Flux output changed: {out}")
    return True


def batch_complete(jobs):
    # Check *all* jobs, even after the first pending item, before occupying the GPU.
    hashes = {p: sha256(p) for p in {src for job in jobs for src in job["_paths"]}}
    states = []
    for job in jobs:
        if job["_request"]["inputs"] != [hashes[p] for p in job["_paths"]]:
            raise ValueError("Flux reference changed while waiting")
        states.append(candidate_complete(job))
    return all(states)


def publish_candidate(job, raw_path: Path):
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_name(out.name + "." + uuid.uuid4().hex + ".partial")
    try:
        shutil.copyfile(raw_path, pending)
        with Image.open(pending) as im:
            if im.format != "PNG" or list(im.size) != job["_request"]["size"]:
                raise ValueError(f"Unexpected Flux output: {im.format}, {im.size}")
            im.load()
        if out.exists():
            raise FileExistsError(out)
        # Publish the receipt first so a waiting client never accepts an incomplete PNG.
        write_json(receipt_path(out), {"request": job["_request"], "sha256": sha256(pending)})
        pending.rename(out)
    finally:
        pending.unlink(missing_ok=True)


async def run_jobs(uri: str, jobs: list[dict], runtime: Path, width: int, height: int, steps: int) -> list[dict]:
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
        for _ in range(90):
            try:
                async with client.get(f"{uri}/system_stats") as r:
                    if r.status == 200:
                        verify_service(await r.json(), runtime / "raw")
                        break
                    r.raise_for_status()
            except (aiohttp.ClientError, TimeoutError):
                await asyncio.sleep(1)
        else:
            raise RuntimeError("ComfyUI did not become ready")

        input_dir = runtime / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        results = []
        for idx, job in enumerate(jobs):
            if candidate_complete(job):
                results.append({"name": job["name"], "out": job["out"], "skipped": True})
                continue
            staged_names = []
            for ridx, src in enumerate(job["_paths"]):
                dst_name = f"previs_{idx}_{ridx}_{src.name}"
                shutil.copyfile(src, input_dir / dst_name)
                if sha256(input_dir / dst_name) != job["_request"]["inputs"][ridx]:
                    raise ValueError(f"Reference changed while staging: {src}")
                staged_names.append(dst_name)

            nodes = build_flux2_previs_graph(
                prompt=job["prompt"],
                seed=int(job["seed"]),
                ref_filenames=staged_names,
                prefix=f"flux2_previs/{job['name']}",
                width=width,
                height=height,
                steps=steps,
            )
            t0 = time.perf_counter()
            hist = await submit_and_wait(client, uri, nodes)
            elapsed = round(time.perf_counter() - t0, 2)
            images = hist["outputs"]["13"]["images"]
            raw_path = (runtime / "raw" / images[0]["subfolder"] / images[0]["filename"]).resolve(strict=True)
            if not raw_path.is_relative_to((runtime / "raw").resolve()):
                raise ValueError("Output outside the isolated runtime")
            out_path = Path(job["out"]).resolve()
            publish_candidate(job, raw_path)
            print(f"[FLUX2_OK] {job['name']} -> {out_path.name} (seed={job['seed']}, {elapsed}s)", flush=True)
            results.append({"name": job["name"], "out": str(out_path), "seed": int(job["seed"]), "seconds": elapsed})
        return results


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, help="Batch JSON file listing jobs [{name, whitebox, refs, prompt, seed, out}]")
    parser.add_argument("--whitebox", type=Path, help="Single-job Blender whitebox PNG")
    parser.add_argument("--refs", type=Path, nargs="*", default=[], help="Single-job actor identity reference PNG(s)")
    parser.add_argument("--prompt", type=str, help="Single-job cinema translation prompt")
    parser.add_argument("--seed", type=int, default=2026120901)
    parser.add_argument("--out", type=Path, help="Single-job output photorealistic PNG")
    parser.add_argument("--name", type=str, default="shot_keyframe")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--port", type=int, default=int(cfg["ports"]["comfyui"]))
    parser.add_argument("--extra-model-paths", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.jobs:
        raw_jobs = json.loads(args.jobs.resolve(strict=True).read_text(encoding="utf-8-sig"))
        base = args.jobs.resolve().parent
        jobs = []
        for j in raw_jobs:
            wb = Path(j["whitebox"])
            wb = wb if wb.is_absolute() else (base / wb)
            outp = Path(j["out"])
            outp = outp if outp.is_absolute() else (base / outp)
            refs = [str(Path(r) if Path(r).is_absolute() else (base / r)) for r in j.get("refs", [])]
            jobs.append({**j, "whitebox": str(wb), "out": str(outp), "refs": refs})
    else:
        if not (args.whitebox and args.prompt and args.out):
            parser.error("Provide --jobs OR (--whitebox, --prompt, --out)")
        jobs = [{
            "name": args.name,
            "whitebox": str(args.whitebox),
            "refs": [str(r) for r in args.refs],
            "prompt": args.prompt,
            "seed": args.seed,
            "out": str(args.out),
        }]

    if args.dry_run:
        checks = []
        for j in jobs:
            nodes = build_flux2_previs_graph(j["prompt"], int(j["seed"]), [Path(j["whitebox"]).name, *[Path(r).name for r in j["refs"]]], j["name"], args.width, args.height, args.steps)
            checks.append({
                "name": j["name"],
                "whitebox_exists": Path(j["whitebox"]).is_file(),
                "refs_exist": all(Path(r).is_file() for r in j["refs"]),
                "out": j["out"],
                "nodes": len(nodes),
            })
        print(json.dumps({"dry_run": True, "count": len(checks), "jobs": checks}, ensure_ascii=False, indent=2))
        return

    jobs = prepare_jobs(jobs, args.width, args.height, args.steps)
    GpuLease, _, probe_port, lease_status = load_gpu_lease_tools(cfg)
    runtime = resolve_repo_path(cfg["runtime_dir"]) / "flux2_previs" / uuid.uuid4().hex
    extra_paths = args.extra_model_paths.resolve() if args.extra_model_paths else resolve_repo_path(cfg["extra_model_paths"])
    lease = GpuLease("h3_quality", port=args.port, purpose="blender-flux2-previs")
    uri = f"http://127.0.0.1:{args.port}"
    proc = None
    try:
        record = acquire_when_idle(lease, cfg, args.port, complete=lambda: batch_complete(jobs))
    except AlreadyComplete:
        print(json.dumps({"skipped": True, "count": len(jobs)}))
        return
    try:
        write_json(runtime / "gpu-lease.json", record)
        with (runtime / "comfy.log").open("ab") as logs:
            proc = subprocess.Popen(
                [
                    sys.executable, "-B", "-u", str(SCRIPT_DIR / "launch_comfy.py"),
                    "--port", str(args.port),
                    "--runtime-dir", str(runtime),
                    "--extra-model-paths", str(extra_paths),
                ],
                stdout=logs, stderr=subprocess.STDOUT, creationflags=FLAGS,
            )
            results = asyncio.run(run_jobs(uri, jobs, runtime, args.width, args.height, args.steps))
            write_json(runtime / f"results-{datetime.now().strftime('%H%M%S')}.json", results)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        listening = probe_port(args.port)
        released = not listening and lease.release()
        cleanup = {
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "port_listening": listening,
            "lease_released": released,
            "lease_status": lease_status(lease.lock_path),
        }
        write_json(runtime / "shutdown.json", cleanup)
        print(json.dumps(cleanup, ensure_ascii=False), flush=True)
        if not released:
            raise RuntimeError(f"Check server {args.port} and lease before retrying")


if __name__ == "__main__":
    main()
