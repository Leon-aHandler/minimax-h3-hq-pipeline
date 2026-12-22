"""Launch isolated official ComfyUI 0.46.0 for native MiniMax H3 two-pass workflows."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_repo_path


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(cfg["ports"]["comfyui"]))
    parser.add_argument("--runtime-dir", type=Path, default=resolve_repo_path(cfg["runtime_dir"]))
    parser.add_argument("--extra-model-paths", type=Path, default=resolve_repo_path(cfg["extra_model_paths"]))
    parser.add_argument("--reserve-vram", default="1.5")
    parser.add_argument("--pytorch-attention", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Use CPU only for isolated analysis nodes")
    args = parser.parse_args()
    launch(args, cfg)


def launch(args: argparse.Namespace, cfg: dict, extra_argv: tuple[str, ...] = ()):
    """Run a dedicated local server. Additional switches come from project code only."""
    comfy_source = Path(cfg["comfyui_root"]).resolve()
    comfy_deps = Path(cfg["comfyui_deps"]).resolve()
    legacy_exclude = Path(cfg["legacy_comfyui_exclude"]).resolve()
    runtime = args.runtime_dir.resolve()
    extra_model_paths = args.extra_model_paths.resolve()
    if not extra_model_paths.is_file():
        fallback = resolve_repo_path("config/extra-model-paths.example.yaml")
        raise FileNotFoundError(
            f"Missing model paths config: {extra_model_paths}. "
            f"Copy {fallback} to {extra_model_paths} and verify your local model directories."
        )

    for folder in ("user", "temp", "input", "raw"):
        (runtime / folder).mkdir(parents=True, exist_ok=True)

    excluded = {comfy_source, comfy_deps, legacy_exclude}
    sys.path[:] = [
        str(comfy_source),
        str(comfy_deps),
        *(item for item in sys.path if item and Path(item).resolve() not in excluded),
    ]
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    sys.dont_write_bytecode = True
    os.chdir(comfy_source)

    sys.argv = [
        str(comfy_source / "main.py"),
        "--listen", "127.0.0.1",
        "--port", str(args.port),
        "--output-directory", str(runtime / "raw"),
        "--input-directory", str(runtime / "input"),
        "--user-directory", str(runtime / "user"),
        "--temp-directory", str(runtime / "temp"),
        "--extra-model-paths-config", str(extra_model_paths),
        "--cpu" if getattr(args, "cpu", False) else "--enable-dynamic-vram",
        "--fast-disk",
        "--cache-none",
        "--reserve-vram", str(args.reserve_vram),
        "--disable-pinned-memory",
        "--disable-partner-nodes",
        "--disable-all-custom-nodes",
        "--disable-auto-launch",
        *extra_argv,
    ]
    if args.pytorch_attention:
        sys.argv.append("--use-pytorch-cross-attention")

    print("ComfyUI launch arguments:", sys.argv, flush=True)
    runpy.run_path(str(comfy_source / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
