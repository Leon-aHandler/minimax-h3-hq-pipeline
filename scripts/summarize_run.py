"""Summarize ComfyUI node durations and sampled whole-card GPU memory for a run."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/summarize_run.py <attempt_dir>")
    attempt = Path(sys.argv[1]).resolve()
    events = [json.loads(row) for row in (attempt / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    nodes = json.loads((attempt / "workflow-api.json").read_text(encoding="utf-8"))
    history = json.loads((attempt / "history.json").read_text(encoding="utf-8"))

    allocations: dict[str, list[int]] = defaultdict(list)
    with (attempt / "gpu.csv").open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    for item in samples:
        allocations[item["node"]].append(int(item["used_mib"]))

    begins = [row for row in events if row["event"] == "executing" and row["data"].get("node")]
    success = next(row for row in events if row["event"] == "execution_success")
    markers = begins + [success]
    stages: dict[str, dict] = {}
    for current, following in zip(markers, markers[1:]):
        node = current["data"]["node"]
        stage = stages.setdefault(
            node,
            {"title": nodes[node]["_meta"]["title"], "seconds": 0.0, "sampled_peak_mib": max(allocations[node], default=None)},
        )
        stage["seconds"] += following["monotonic_s"] - current["monotonic_s"]
    for stage in stages.values():
        stage["seconds"] = round(stage["seconds"], 3)

    server_times = {
        kind: data["timestamp"]
        for kind, data in history["status"]["messages"]
        if kind in {"execution_start", "execution_success"}
    }
    exports = json.loads((attempt / "exports.json").read_text(encoding="utf-8"))
    for item in exports.values():
        with Path(item["copy"]).open("rb") as fp:
            item["sha256"] = hashlib.file_digest(fp, "sha256").hexdigest()
    config = json.loads((attempt / "configuration.json").read_text(encoding="utf-8"))
    comparisons = [
        ("prompt_encode", ("5",)),
        ("pass1_sampler", ("10",)),
        ("pass1_decode_and_save", ("11", "12", "13", "14")),
        ("latent_upscale", ("22",)),
        ("pass2_sampler", ("25",)),
        ("pass2_decode_and_save", ("26", "27", "29", "28")),
    ]
    summary = {
        "prompt_id": success["data"]["prompt_id"],
        "config": config,
        "server_seconds": (server_times["execution_success"] - server_times["execution_start"]) / 1000,
        "whole_card_peak_mib": max(int(row["used_mib"]) for row in samples),
        "gpu_samples": len(samples),
        "monitor_poll_sleep_seconds": 0.7,
        "notes": "Durations include node-local model loading. Whole GPU memory includes desktop processes.",
        "node_durations": stages,
        "stages": {label: round(sum(stages[n]["seconds"] for n in ids), 3) for label, ids in comparisons},
        "complete_progress": {
            n: [row["data"]["value"] for row in events if row["event"] == "progress" and row["data"].get("node") == n]
            for n in ("10", "25")
        },
        "outputs": exports,
        "shutdown": json.loads((attempt / "shutdown.json").read_text(encoding="utf-8")),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (attempt / "performance-summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
