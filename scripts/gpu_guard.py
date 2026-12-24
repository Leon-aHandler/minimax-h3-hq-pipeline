"""Read-only idle probes before the project's existing single-card GPU lease."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_loader import load_config, load_gpu_lease_tools
from h3_preflight import sha256


class GpuBusy(RuntimeError):
    pass


class AlreadyComplete(RuntimeError):
    pass


def copy_new(source: Path, target: Path, raw: Path):
    """Publish a new file without overwriting an output that appeared during the job."""
    source = source.resolve(strict=True)
    if not source.is_relative_to(raw.resolve()):
        raise ValueError("Unexpected output outside the server's raw directory")
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if sha256(source) != sha256(target):
        raise OSError(f"Copy verification failed: {target}")


class OutputReceipt:
    """Only skip a named output when both the recipe and every exported byte still match."""

    def __init__(self, runtime, outputs, nodes, staged=None, *, attention=False):
        self.outputs = [p.resolve() for p in outputs if p is not None]
        names = [os.path.normcase(str(path)) for path in self.outputs]
        key = hashlib.sha256(json.dumps(names).encode()).hexdigest()
        self.path = runtime / "generation-receipts" / (key + ".json")
        # Per-attempt input names are random. The image and audio bytes define their identity.
        graph = {}
        for n, node in nodes.items():
            inputs = node["inputs"].copy()
            if node["class_type"] in ("LoadImage", "LoadAudio"):
                field = "image" if node["class_type"] == "LoadImage" else "audio"
                inputs[field] = staged[inputs[field]]
            graph[n] = [node["class_type"], inputs]
        self._graph = graph
        self._attention = attention
        self.digest = self._digest()
        self.knowledge = None
        if hasattr(nodes, "knowledge_original"):
            self.knowledge = dict(source=nodes.knowledge_source_sha,
                                  original=self._digest(nodes.knowledge_original),
                                  prompt=nodes.knowledge_final)

    def _digest(self, prompt=None):
        graph = self._graph
        if prompt is not None:
            graph = graph.copy()
            for key in ("5", "31"):
                if key in graph and "prompt" in graph[key][1]:
                    kind, inputs = graph[key]
                    graph[key] = [kind, dict(inputs, prompt=prompt)]
        return hashlib.sha256(json.dumps([graph, self._attention], sort_keys=True).encode()).hexdigest()

    def _matches(self, record):
        if self.knowledge is None:
            return record["request"] == self.digest
        # A named take is a replay. Verify the unmodified recipe, then recompute the
        # original rendered graph signature with just the previously applied direction.
        if "knowledge" not in record:
            return record["request"] in (self.digest, self.knowledge["original"])  # pre-integration take
        saved = record["knowledge"]
        return (saved["source"] == self.knowledge["source"]
                and saved["original"] == self.knowledge["original"]
                and isinstance(saved["prompt"], str)
                and record["request"] == self._digest(saved["prompt"]))

    def complete(self):
        if not any(p.exists() for p in self.outputs):
            return False
        if self.path.is_file() and all(p.is_file() for p in self.outputs):
            record = json.loads(self.path.read_text(encoding="utf-8"))
            if self._matches(record) and record["files"] == [sha256(p) for p in self.outputs]:
                self.result = record["result"]
                return True
        raise FileExistsError(f"Existing output is incomplete, different or unverified: {self.outputs}")

    def save(self, result):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(request=self.digest, files=[sha256(p) for p in self.outputs], result=result)
        if self.knowledge is not None:
            record["knowledge"] = self.knowledge
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(self.path)


def snapshot(cfg: dict, port: int) -> dict:
    opts = cfg.get("gpu_idle", {})
    factory, queue, listening, status = load_gpu_lease_tools(cfg)
    lock = factory("h3_quality", port=port, purpose="read-only-check").lock_path
    state = status(lock)
    reasons = ["lease"] if state["locked"] else []
    queues = {}
    ports = {port, *cfg["ports"].values(), *opts.get("queue_ports", [])}
    for p in sorted(ports):
        if listening(p):
            try:
                queues[p] = queue(f"http://127.0.0.1:{p}")["busy"]
            except (OSError, RuntimeError, ValueError, KeyError):
                queues[p] = "unknown"
            if p == port or queues[p]:
                reasons.append(f"port {p}")
    raw = subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=6, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    used, total, busy = map(int, raw.strip().split(","))
    if not 0 <= used <= total or total < 1 or not 0 <= busy <= 100:
        raise ValueError("Invalid GPU telemetry")
    if used > opts.get("max_used_mib", 3584):
        reasons.append("memory")
    if busy > opts.get("max_gpu_pct", 15):
        reasons.append("load")
    return dict(used_mib=used, total_mib=total, gpu_pct=busy, queues=queues,
                locked=state["locked"], stale=state["stale"], reasons=reasons)


def require_idle(cfg: dict, port: int):
    stable = float(cfg.get("gpu_idle", {}).get("stable_seconds", 6))
    if not 0 < stable <= 3600:
        raise ValueError("Invalid idle window")
    start = time.monotonic()
    while True:
        state = snapshot(cfg, port)
        if state["reasons"]:
            raise GpuBusy(json.dumps(state))
        remaining = stable - (time.monotonic() - start)
        if remaining <= 0:
            return state
        time.sleep(min(2.0, remaining))


def acquire_when_idle(lease, cfg, port, *, complete=None):
    """Never reclaim a stale lock. Do not retry execution failures or writes."""
    poll = float(cfg.get("gpu_idle", {}).get("poll_seconds", 1800))
    if not 0 < poll <= 43200:
        raise ValueError("Invalid polling interval")

    def check():
        if complete is not None and complete():
            raise AlreadyComplete("Output completed while waiting, skipping duplicate job")

    while True:
        check()
        try:
            require_idle(cfg, port)
            check()
            record = lease.acquire()
        except AlreadyComplete:
            raise
        except (GpuBusy, RuntimeError) as exc:
            # Only genuine races / queue conflicts are recoverable. No forced reclaim.
            if not isinstance(exc, GpuBusy) and type(exc).__name__ not in (
                "GpuLeaseConflictError", "GpuEndpointError"
            ) and not isinstance(exc.__cause__, FileExistsError):
                raise
            print(f"GPU occupied, retry in {poll:g}s. {exc}", file=sys.stderr, flush=True)
            time.sleep(poll)
            continue
        try:
            check()
        except BaseException:
            lease.release()
            raise
        return record


if __name__ == "__main__":
    config = load_config()
    print(json.dumps(snapshot(config, config["ports"]["comfyui"]), indent=2))
