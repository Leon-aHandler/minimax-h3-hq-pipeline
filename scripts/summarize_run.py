"""Summarize ComfyUI node durations and sampled whole-card GPU memory for a run."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys


def _optional_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _graph_config(nodes: dict) -> dict:
    def inputs(node):
        return nodes.get(node, {}).get("inputs", {})

    first, target = inputs("5"), inputs("22") or inputs("31")
    return {
        "mode": "FL2VA" if "last_frame" in first else "I2VA" if "first_frame" in first else "T2VA",
        "pass1_width": first.get("width"), "pass1_height": first.get("height"),
        "width": target.get("width"), "height": target.get("height"), "frames": first.get("length"),
        "pass1_steps": inputs("9").get("steps"), "pass2_steps": inputs("24").get("steps"),
        "seed1": inputs("7").get("noise_seed"), "seed2": inputs("23").get("noise_seed"),
        "recipe": "turbo" if "20" in nodes else "base", "denoise": inputs("24").get("denoise"),
        "keep_pass1_mp4": "14" in nodes, "mid_frame_idx": inputs("35").get("frame_idx"),
        "audio_guide": "37" in nodes,
    }


def _outputs(attempt: Path, nodes: dict, history: dict, result: dict) -> dict:
    exports = _optional_json(attempt / "exports.json")
    raw = ((attempt if (attempt / "request.json").is_file() else attempt.parent) / "raw").resolve()
    outputs = {}
    for node, key in (("14", "pass1_out"), ("28", "out")):
        saved = history.get("outputs", {}).get(node, {})
        if node not in nodes and node not in exports and not saved:
            continue
        item = dict(exports.get(node, {}))
        outputs[node] = item
        if key in result and node not in exports:
            item["copy"] = result[key]
        if node == "28" and "bytes" in result:
            item["bytes"] = result["bytes"]
        files = [
            (raw / video.get("subfolder", "") / video["filename"]).resolve()
            for values in saved.values() if isinstance(values, list)
            for video in values if isinstance(video, dict) and video.get("filename", "").endswith(".mp4")
        ]
        # A queued FL2VA destination may be renamed or reused by the next take.
        # Only the recorded raw artifact identifies that take, never a filename guess.
        item.update(status="missing", sha256=None)
        if len(files) == 1 and files[0].is_relative_to(raw):
            item["original"] = str(files[0])
        elif files:
            item["status"] = "invalid_history"
            continue
        # Preserve the T2VA contract of hashing the explicit export when retained.
        copy = Path(item["copy"]) if "31" not in nodes and node in exports and item.get("copy") else None
        source = copy if copy and copy.is_file() else (files[0] if files else None)
        if source is None or not source.is_file():
            continue
        size = source.stat().st_size
        if item.get("bytes", size) != size:
            item.update(status="size_mismatch", actual_bytes=size)
            continue
        with source.open("rb") as fp:
            item.update(status="ok", bytes=size, hashed_path=str(source),
                        sha256=hashlib.file_digest(fp, "sha256").hexdigest())
    return outputs


def summarize(attempt: Path) -> dict:
    """Read the attempt without modifying it, including incomplete or interrupted runs."""
    attempt = attempt.resolve()
    nodes = json.loads((attempt / "workflow-api.json").read_text(encoding="utf-8"))
    event_path = attempt / "events.jsonl"
    events = []
    if event_path.is_file():
        with event_path.open(encoding="utf-8") as stream:
            events = [json.loads(row) for row in stream if row.strip()]
    history = _optional_json(attempt / "history.json")
    result = _optional_json(attempt / "result.json")

    allocations: dict[str, list[int]] = defaultdict(list)
    if (attempt / "gpu.csv").is_file():
        with (attempt / "gpu.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if (row.get("used_mib") or "").strip().isdigit():
                    allocations[row["node"]].append(int(row["used_mib"]))
    samples = [value for values in allocations.values() for value in values]

    terminal = {"execution_success", "execution_error", "execution_interrupted"}
    markers = [row for row in events if row["event"] == "executing" and row["data"].get("node")]
    end = next((row for row in events if row["event"] in terminal), None)
    if end:
        markers.append(end)
    stages: dict[str, dict] = {}
    for current, following in zip(markers, markers[1:]):
        node = current["data"]["node"]
        stage = stages.setdefault(
            node,
            {"title": nodes[node].get("_meta", {}).get("title", node), "seconds": 0.0,
             "sampled_peak_mib": max(allocations[node], default=None)},
        )
        stage["seconds"] += following["monotonic_s"] - current["monotonic_s"]
    for stage in stages.values():
        stage["seconds"] = round(stage["seconds"], 3)

    messages = dict(history.get("status", {}).get("messages", []))
    status = end["event"] if end else next((k for k in messages if k in terminal), "incomplete")
    start_ms = messages.get("execution_start", {}).get("timestamp")
    end_ms = messages.get(status, {}).get("timestamp")
    prompt_id = next((row["data"]["prompt_id"] for row in events if row["data"].get("prompt_id")), None)
    config = _optional_json(attempt / "configuration.json")
    if not config or "31" in nodes:
        config = {**_graph_config(nodes), **config}
    comparisons = [
        ("prompt_encode", ("5", "35", "38")),
        ("pass1_sampler", ("10",)),
        ("pass1_decode_and_save", ("11", "12", "13", "14")),
        ("latent_upscale", ("22",)),
        ("pass2_conditioning", ("31", "36", "39")),
        ("pass2_sampler", ("25",)),
        ("pass2_decode_and_save", ("26", "27", "29", "28")),
    ]
    return {
        "prompt_id": prompt_id or messages.get(status, {}).get("prompt_id"),
        "status": status,
        "config": config,
        "elapsed_s": result.get("elapsed_s"),
        "server_seconds": (end_ms - start_ms) / 1000 if None not in (start_ms, end_ms) else None,
        "whole_card_peak_mib": max(samples, default=None),
        "gpu_samples": len(samples),
        "monitor_poll_sleep_seconds": 0.7,
        "notes": "Durations include node-local model loading. Whole GPU memory includes desktop processes.",
        "node_durations": stages,
        "stages": {label: round(sum(stages[n]["seconds"] for n in ids if n in stages), 3)
                   for label, ids in comparisons if any(n in stages for n in ids)},
        "complete_progress": {
            n: [row["data"]["value"] for row in events if row["event"] == "progress" and row["data"].get("node") == n]
            for n in ("10", "25")
        },
        "outputs": _outputs(attempt, nodes, history, result),
        "shutdown": _optional_json(attempt / "shutdown.json"),
    }


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/summarize_run.py <attempt_dir>")
    attempt = Path(sys.argv[1]).resolve()
    summary = summarize(attempt)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (attempt / "performance-summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
