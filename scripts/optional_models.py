"""Fetch selected, SHA-256 pinned optional models into an isolated runtime tree."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_loader import load_config, resolve_repo_path
from h3_preflight import sha256

H3 = "Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/"
CONTROL = "model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors"
REF = "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
SAM = "checkpoints/sam3.1_multiplex_fp16.safetensors"
MODELS = {
    "depth": ("geometry_estimation/depth_anything_3_small.safetensors",
              "Comfy-Org/Depth-Anything-3/resolve/8265be070134dc7459217308cdc03109bde199b0/"
              "geometry_estimation/depth_anything_3_small.safetensors",
              137254980, "9c0a53d157c5b315d4c82908a43d93eeaa3a9ac3de9d15c2b4242ef46b5508ad"),
    "sam": (SAM, "Comfy-Org/sam3.1/resolve/7bb8374780a725b4353ed31f3a9395c9742b5621/" + SAM,
            1745546848, "9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03"),
    "control": (CONTROL, H3 + CONTROL, 2296635360, "9c645c0a308c8af361efd43b409710f6f8fec0db297c29503e141a84991fed0c"),
    "reference": (REF, H3 + REF, 20970379616, "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"),
}


def root_dir():
    cfg = load_config()
    return resolve_repo_path(cfg.get("optional_models_dir") or Path(cfg["runtime_dir"]) / "optional-models")


def model_path(name):
    return root_dir() / MODELS[name][0]


def verified_path(name):
    path = model_path(name)
    _, _, size, expected = MODELS[name]
    if not path.is_file() or path.stat().st_size != size or sha256(path) != expected:
        raise ValueError(f"{name} missing or corrupt: {path}. Check optional_models.py --verify")
    return path


def fetch(name):
    target = model_path(name)
    if target.exists():
        return verified_path(name)
    _, remote, size, expected = MODELS[name]
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_suffix(".partial")
    remaining = size - (part.stat().st_size if part.exists() else 0)
    if shutil.disk_usage(target.parent).free < remaining + 1024**3:
        raise OSError("Insufficient space for " + name)
    lock = part.with_suffix(".downloading")
    lock.touch(exist_ok=False)
    try:
        for retry in range(5):
            offset = part.stat().st_size if part.exists() else 0
            if offset >= size:
                break
            req = Request("https://huggingface.co/" + remote, headers={"Range": f"bytes={offset}-"})
            try:
                with urlopen(req, timeout=60) as stream:
                    if stream.status == 206:
                        if stream.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                            raise ValueError("Unexpected byte range")
                    elif stream.status != 200 or offset:
                        raise ValueError("Server declined resume")
                    with part.open("ab") as fp:
                        progress = fp.tell()
                        while chunk := stream.read(1024 * 1024):
                            if fp.tell() + len(chunk) > size:
                                raise ValueError("Unexpected model size")
                            fp.write(chunk)
                            if fp.tell() - progress >= 512 * 1024**2:
                                progress = fp.tell()
                                print(f"{name} {progress/size:.1%}", flush=True)
            except (OSError, URLError) as exc:
                if retry == 4:
                    raise
                print(f"Retrying {name}: {type(exc).__name__}", flush=True)
                time.sleep(2 ** retry)
        if part.stat().st_size != size or sha256(part) != expected:
            raise ValueError(f"Unverified partial download: {part}")
        if target.exists():
            raise FileExistsError(target)
        part.rename(target)
    finally:
        lock.unlink()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", choices=MODELS, nargs="+", default=[])
    parser.add_argument("--verify", action="store_true", help="Hash all installed weights")
    args = parser.parse_args()
    for key, (path, source, size, digest) in MODELS.items():
        if key in args.fetch:
            print(f"Fetching {key} ({size / 1e9:.2f} GB)", flush=True)
            fetch(key)
        found = model_path(key)
        state = "absent"
        if found.exists():
            state = "present, unchecked"
            if args.verify or key in args.fetch:
                verified_path(key)
                state = "verified"
        print(json.dumps(dict(model=key, path=str(found), status=state, source=source, sha256=digest)), flush=True)
