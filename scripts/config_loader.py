"""Centralized configuration, path resolution, and single-GPU lease helper."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import sys
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "paths.example.json"
LOCAL_CONFIG = REPO_ROOT / "config" / "paths.local.json"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load default config merged with optional local override JSON."""
    data = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    override = config_path
    if override is None:
        env_path = os.environ.get("H3_PIPELINE_CONFIG")
        override = Path(env_path) if env_path else (LOCAL_CONFIG if LOCAL_CONFIG.is_file() else None)
    if override and override.is_file():
        local_data = json.loads(override.read_text(encoding="utf-8"))
        for key, value in local_data.items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key] = {**data[key], **value}
            else:
                data[key] = value
    return data


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve relative paths against the repository root."""
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def resolve_binary(value: str, fallback_name: str) -> Path:
    """Resolve an executable from config path or system PATH."""
    candidate = Path(value)
    try:
        if candidate.is_file():
            return candidate
    except OSError:
        pass
    located = shutil.which(value) or shutil.which(fallback_name)
    if located:
        return Path(located)
    return candidate


def _fallback_probe_port(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _fallback_check_comfy_queue(endpoint: str) -> dict[str, Any]:
    opener = build_opener(ProxyHandler({}))
    with opener.open(Request(endpoint.rstrip("/") + "/queue"), timeout=3) as resp:
        payload = json.load(resp)
    running = len(payload.get("queue_running") or [])
    pending = len(payload.get("queue_pending") or [])
    return {"running": running, "pending": pending, "busy": bool(running or pending)}


class _StandaloneGpuLease:
    """Lightweight PID lockfile fallback when drama-studio is not installed."""

    def __init__(self, engine: str, port: int, purpose: str, lock_path: Path):
        self.engine = engine
        self.port = port
        self.purpose = purpose
        self.lock_path = lock_path
        self.lease: dict[str, Any] | None = None

    def acquire(self) -> dict[str, Any]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "engine": self.engine,
            "port": self.port,
            "purpose": self.purpose,
            "pid": os.getpid(),
            "acquired_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(f"GPU lockfile already exists: {self.lock_path}") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
        self.lease = record
        return record

    def release(self) -> bool:
        if self.lease is None:
            return False
        if _fallback_status(self.lock_path)["lease"] != self.lease:
            return False
        self.lock_path.unlink()
        self.lease = None
        return True


def _fallback_status(lock_path: Path) -> dict[str, Any]:
    if not lock_path.is_file():
        return {"locked": False, "stale": False, "lock_path": str(lock_path), "lease": None}
    try:
        lease = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        lease = None
    return {"locked": True, "stale": False, "lock_path": str(lock_path), "lease": lease}


def load_gpu_lease_tools(cfg: dict[str, Any]):
    """Prefer a shared lease, with standalone mode for hosts without a configured coordinator."""
    drama_studio_root = Path(cfg.get("drama_studio_root") or "")
    if cfg.get("drama_studio_root") and drama_studio_root.is_dir():
        root_str = str(drama_studio_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            from drama_studio.gpu_lease import GpuLease, check_comfy_queue, probe_port, status
            return GpuLease, check_comfy_queue, probe_port, status
        except ImportError as exc:
            raise RuntimeError("Configured shared GPU lease is unavailable") from exc
    if cfg.get("drama_studio_root") and cfg.get("gpu_idle", {}).get("require_shared_lease"):
        raise RuntimeError("Shared lease path missing. Check drama_studio_root or explicitly use standalone mode.")

    lock_path = resolve_repo_path(cfg.get("runtime_dir", "runtime")) / "gpu.lock"

    def make_lease(engine: str, port: int, purpose: str):
        return _StandaloneGpuLease(engine=engine, port=port, purpose=purpose, lock_path=lock_path)

    return make_lease, _fallback_check_comfy_queue, _fallback_probe_port, _fallback_status
