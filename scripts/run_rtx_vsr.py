"""Run optional NVIDIA RTX VSR ULTRA post-upscale and verify bit-identical AAC audio."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, load_gpu_lease_tools, resolve_repo_path
from gpu_guard import AlreadyComplete, OutputReceipt, acquire_when_idle
from qa_media import EXPORT, FFPROBE, FPS, FRAMES, clip_evidence, ff, file_hash, run, source_video, write_json
from run_two_pass import gpu_samples, verify_service

OPENER = build_opener(ProxyHandler({}))


def api(base_url: str, path: str, data=None):
    request = Request(base_url + path)
    if data is not None:
        request.add_header("Content-Type", "application/json")
        request.data = json.dumps(data).encode("utf-8")
    with OPENER.open(request, timeout=6) as response:
        return json.load(response)


def make_graph(source_name: str, scale: float, quality: str = "ULTRA", strength: float = 1.0):
    return {
        "6": {"class_type": "LoadVideo", "inputs": {"file": source_name}},
        "7": {"class_type": "GetVideoComponents", "inputs": {"video": ["6", 0]}},
        "1": {
            "class_type": "RTXVideoSuperResolution",
            "inputs": {
                "images": ["7", 0],
                "resize_type": "scale by multiplier",
                "resize_type.scale": scale,
                "quality": quality,
                "strength": strength,
                "image_encoding": "8-bit RGB",
            },
        },
        "8": {
            "class_type": "CreateVideo",
            "inputs": {
                "images": ["1", 0],
                "audio": ["7", 1],
                "fps": ["7", 2],
                "bit_depth": 8,
                "color_space": "sRGB",
                "chroma_subsampling": "420",
            },
        },
        "9": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["8", 0],
                "filename_prefix": "pass2-rtx-vsr-ultra",
                "format": "mp4",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": 15.0,
            },
        },
    }


def completed_render(attempt: Path, history: dict, prompt_id: str):
    result = history["status"]
    if not result["completed"] or result["status_str"] != "success":
        raise RuntimeError(f"RTX VSR prompt {prompt_id} failed. See {attempt / 'history.json'}")
    artifacts = [
        item
        for items in history["outputs"]["9"].values()
        if isinstance(items, list)
        for item in items
        if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")
    ]
    if len(artifacts) != 1:
        raise RuntimeError(f"Expected one VSR MP4 for {prompt_id}")
    item = artifacts[0]
    raw = (attempt / "raw").resolve()
    candidate = (raw / item["subfolder"] / item["filename"]).resolve(strict=True)
    candidate.relative_to(raw)
    stage_ms = {
        name: event["timestamp"]
        for name, event in result["messages"]
        if name in ("execution_start", "execution_success")
        and "timestamp" in event
        and event.get("prompt_id") == prompt_id
    }
    return candidate, {
        "prompt_id": prompt_id,
        "server_execution_start_ms": stage_ms["execution_start"],
        "server_execution_success_ms": stage_ms["execution_success"],
        "server_execution_seconds": round((stage_ms["execution_success"] - stage_ms["execution_start"]) / 1000, 3),
    }


def render(base_url: str, attempt: Path, process: subprocess.Popen, graph: dict):
    for _ in range(90):
        if process.poll() is not None:
            raise RuntimeError(f"RTX VSR server exited with {process.returncode}. See {attempt / 'comfy.log'}")
        try:
            stats = api(base_url, "/system_stats")
            verify_service(stats, attempt / "raw")
            write_json(attempt / "system-stats.json", stats)
            break
        except (URLError, TimeoutError):
            time.sleep(1)
    else:
        raise TimeoutError("RTX VSR server startup timed out")

    kinds = sorted({node["class_type"] for node in graph.values()})
    write_json(attempt / "node-schemas.json", {kind: api(base_url, f"/object_info/{kind}")[kind] for kind in kinds})
    prompt_id = str(uuid4())
    request = {"prompt": graph, "prompt_id": prompt_id, "client_id": prompt_id}
    # Schema requests may take time. Reconfirm the isolated server before POST.
    if process.poll() is not None:
        raise RuntimeError("RTX VSR server exited before submission")
    verify_service(api(base_url, "/system_stats"), attempt / "raw")
    write_json(attempt / "submission.json", request)
    submitted = time.perf_counter()
    try:
        receipt = api(base_url, "/prompt", request)
        write_json(attempt / "receipt.json", receipt)
        if receipt.get("prompt_id") != prompt_id:
            raise RuntimeError("ComfyUI accepted a different prompt id")
    except HTTPError as error:
        (attempt / "submission-error.json").write_bytes(error.read())
        raise
    except (URLError, TimeoutError) as error:
        write_json(attempt / "submission-transport-error.json", {"prompt_id": prompt_id, "error": str(error)})

    while time.perf_counter() - submitted < 600:
        if process.poll() is not None:
            raise RuntimeError(f"RTX VSR server exited during prompt {prompt_id}. See {attempt / 'comfy.log'}")
        try:
            history = api(base_url, f"/history/{prompt_id}").get(prompt_id)
        except (URLError, TimeoutError):
            history = None
        if history is not None:
            break
        time.sleep(0.8)
    else:
        write_json(attempt / "deadline-queue.json", api(base_url, "/queue"))
        raise TimeoutError(f"No terminal result for original RTX VSR prompt {prompt_id}")
    write_json(attempt / "history.json", history)
    candidate, measurements = completed_render(attempt, history, prompt_id)
    measurements["submit_to_history_seconds"] = round(time.perf_counter() - submitted, 3)
    return candidate, measurements


def aac_packets(path: Path) -> list[dict]:
    result = run(
        FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_packets", "-show_data_hash", "sha256",
        "-show_entries", "packet=pts,dts,duration,size,data_hash,side_data_list", "-of", "json", path,
    )
    return json.loads(result.stdout)["packets"]


def source_evidence(path: Path, frames: int) -> dict:
    evidence = clip_evidence(path, tracks=1, expected_frames=frames, expected_fps=FPS)
    audio = next(s for s in evidence["ffprobe"]["streams"] if s["codec_type"] == "audio")
    if audio["codec_name"] != "aac":
        raise ValueError("RTX VSR requires a stereo AAC source track")
    return evidence


def verify(source: Path, before: dict, candidate: Path, stage: Path, output: Path, scale: float, quality: str) -> dict:
    ff("-i", candidate, "-i", source, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", stage)
    after = clip_evidence(stage, tracks=1, expected_frames=before["frames"], expected_fps=FPS)
    first, second = [source_video(evidence["ffprobe"]) for evidence in (before, after)]
    width, height = (max(8, round(int(first[axis] * scale) / 8) * 8) for axis in ("width", "height"))
    if (second["width"], second["height"], second["codec_name"], second["pix_fmt"]) != (width, height, "h264", "yuv420p"):
        raise RuntimeError(f"Incorrect VSR video format: {second}")
    if before["frame_pts_s"] != after["frame_pts_s"]:
        raise RuntimeError("VSR output changed video frame timestamps")
    for field in ("color_range", "color_space", "color_primaries", "color_transfer"):
        if first.get(field) != second.get(field):
            raise RuntimeError(f"VSR output changed {field}")
    source_audio = next(stream for stream in before["ffprobe"]["streams"] if stream["codec_type"] == "audio")
    delivered_audio = next(stream for stream in after["ffprobe"]["streams"] if stream["codec_type"] == "audio")
    for field in ("sample_rate", "channels", "time_base", "start_pts", "duration_ts"):
        if source_audio.get(field) != delivered_audio.get(field):
            raise RuntimeError(f"VSR output changed AAC metadata: {field}")
    packets = aac_packets(source)
    if source_audio["codec_name"] != "aac" or delivered_audio["codec_name"] != "aac" or not packets:
        raise RuntimeError("VSR verification expected an AAC stream with packets")
    if packets != aac_packets(stage):
        raise RuntimeError("Original AAC packet bytes, priming or timestamps changed")
    if before["decoded_stereo_pcm_sha256"] != after["decoded_stereo_pcm_sha256"]:
        raise RuntimeError("Original decoded PCM changed")
    after["path"] = str(output)
    return {
        "source_sha256": before["sha256"],
        "source_video": first,
        "output": after,
        "original_aac_packets_byte_and_timing_identical": len(packets),
        "output_size": [width, height],
        "output_quality": quality,
        "scale_multiplier": scale,
    }


def publish(attempt: Path, source: Path, staged_source: Path, before: dict, candidate: Path,
            measurements: dict, output: Path, scale: float, quality: str):
    with (attempt / "gpu.csv").open(newline="", encoding="utf-8") as log:
        samples = list(csv.DictReader(log))
    render_samples = [
        int(record["used_mib"])
        for record in samples
        if measurements["server_execution_start_ms"]
        <= datetime.fromisoformat(record["local_time"]).timestamp() * 1000
        <= measurements["server_execution_success_ms"]
    ]
    if not render_samples:
        raise RuntimeError("No RTX VSR GPU samples recorded")
    measurements.update(render_samples=len(render_samples), sampled_render_peak_mib=max(render_samples))
    stage = attempt / ("verified-pending-" + uuid4().hex[:8] + ".mp4")
    started = time.perf_counter()
    result = verify(staged_source, before, candidate, stage, output, scale, quality)
    measurements["remux_and_qa_seconds"] = round(time.perf_counter() - started, 3)
    result.update(source=str(source), rendered_video=str(candidate), staged_output=str(stage), **measurements)
    write_json(attempt / "verification.json", result)
    output.parent.mkdir(parents=True, exist_ok=True)
    os.link(stage, output)
    return {"output": str(output), "evidence": str(attempt / "verification.json"), **measurements}


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=EXPORT / "pass2-latent-refine-native-av.mp4")
    parser.add_argument("--output", type=Path, default=EXPORT / "pass2-rtx-vsr-ultra.mp4")
    parser.add_argument("--frames", type=int, default=FRAMES,
                        help=f"Expected input and output frame count at {FPS} fps (default {FRAMES})")
    parser.add_argument("--scale", type=float, default=1.25)
    parser.add_argument("--quality", default="ULTRA")
    parser.add_argument("--port", type=int, default=int(cfg["ports"]["rtx_vsr"]))
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")

    source = args.source.resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".mp4":
        parser.error("The RTX VSR input must be an existing MP4")

    runtime_dir = resolve_repo_path(cfg["runtime_dir"])
    source_hash = file_hash(source)
    args.output = args.output.absolute()

    # Preserve old 124-frame receipts. A different timing contract must never skip its own QA.
    identity = source_hash if args.frames == FRAMES else f"{source_hash}:frames={args.frames}"
    receipt = OutputReceipt(runtime_dir, [args.output], make_graph(identity, args.scale, args.quality))
    if receipt.complete():
        print(json.dumps({**receipt.result, "skipped": True}, ensure_ascii=False))
        return
    attempt = runtime_dir / ("rtx-vsr-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    for directory in ("input", "raw", "user", "temp"):
        (attempt / directory).mkdir(parents=True, exist_ok=True)
    staged_source = attempt / "input" / "input.mp4"
    shutil.copyfile(source, staged_source)
    if source_hash != file_hash(staged_source):
        raise RuntimeError("Source changed during staging")
    before = source_evidence(staged_source, args.frames)

    graph = make_graph(staged_source.name, scale=args.scale, quality=args.quality)
    write_json(attempt / "workflow-api.json", graph)
    write_json(attempt / "source.json", {"path": str(source), "sha256": before["sha256"],
                                         "frames": before["frames"], "fps": before["fps"]})

    GpuLease, _, probe_port, status = load_gpu_lease_tools(cfg)
    lease = GpuLease("h3_quality", port=args.port, purpose="minimax-h3-hq-pipeline-rtx-vsr")
    marker = {"node": "startup"}
    stopping = Event()
    monitor = Thread(target=gpu_samples, args=(attempt / "gpu.csv", stopping, marker), daemon=True)
    process = None
    base_url = f"http://127.0.0.1:{args.port}"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    try:
        record = acquire_when_idle(lease, cfg, args.port, complete=receipt.complete)
    except AlreadyComplete:
        print(json.dumps({**receipt.result, "skipped": True}, ensure_ascii=False))
        return
    try:
        try:
            write_json(attempt / "gpu-lease.json", record)
            monitor.start()
            with (attempt / "comfy.log").open("wb") as logs:
                process = subprocess.Popen(
                    [sys.executable, "-B", "-u", str(SCRIPT_DIR / "launch_rtx_vsr.py"), str(attempt), str(args.port)],
                    stdin=subprocess.DEVNULL, stdout=logs, stderr=subprocess.STDOUT, creationflags=creationflags,
                )
                write_json(attempt / "service.json", {"pid": process.pid, "port": args.port})
                marker["node"] = "VSR render"
                candidate, measurements = render(base_url, attempt, process, graph)
        finally:
            marker["node"] = "shutdown"
            stopping.set()
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            if monitor.ident is not None:
                monitor.join(timeout=8)
            if process is not None:
                until = time.monotonic() + 5
                while probe_port(args.port) and time.monotonic() < until:
                    time.sleep(0.15)
        if probe_port(args.port):
            raise RuntimeError("RTX VSR server is still listening")
        # Keep the lease until the verified file and receipt are both visible.
        result = publish(attempt, source, staged_source, before, candidate, measurements, args.output, args.scale, args.quality)
        receipt.save(result)
    finally:
        still_listening = probe_port(args.port)
        stopped = process is None or process.poll() is not None
        released = stopped and not still_listening and lease.release()
        write_json(
            attempt / "shutdown.json",
            {
                "pid": process.pid if process else None,
                "port_listening": still_listening,
                "process_exit": process.poll() if process else None,
                "lease_released": released,
                "lease_status": status(lease.lock_path),
            },
        )
    if still_listening or not released:
        raise RuntimeError("RTX VSR server shutdown or GPU lease release could not be verified")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
