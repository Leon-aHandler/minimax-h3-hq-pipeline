"""Launch isolated ComfyUI with only the NVIDIA VFX extension for RTX VSR."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()

    attempt = args.attempt.resolve()
    rtx_root = Path(cfg["rtx_vsr_root"]).resolve()
    comfy_core = Path(cfg["comfyui_root"]).resolve()
    comfy_deps = Path(cfg["comfyui_deps"]).resolve()
    legacy_exclude = Path(cfg["legacy_comfyui_exclude"]).resolve()

    preferred = (comfy_core, rtx_root / "deps", comfy_deps)
    excluded = {path.resolve() for path in (*preferred, legacy_exclude)}
    sys.path[:] = [
        *(str(path) for path in preferred),
        *(path for path in sys.path if path and Path(path).resolve() not in excluded),
    ]
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    sys.dont_write_bytecode = True
    os.chdir(comfy_core)

    sys.argv = [
        str(comfy_core / "main.py"),
        "--listen", "127.0.0.1",
        "--port", str(args.port),
        "--base-directory", str(rtx_root),
        "--input-directory", str(attempt / "input"),
        "--output-directory", str(attempt / "raw"),
        "--user-directory", str(attempt / "user"),
        "--temp-directory", str(attempt / "temp"),
        "--disable-all-custom-nodes",
        "--whitelist-custom-nodes", "ComfyUI_Nvidia_VFX_Nodes",
        "--disable-partner-nodes",
        "--offline",
        "--disable-auto-launch",
        "--cache-none",
    ]
    print("RTX VSR isolated ComfyUI:", sys.argv, flush=True)
    runpy.run_path(str(comfy_core / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
