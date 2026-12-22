"""Launch one isolated ComfyUI instance with only the H3 checkpoint extension."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_loader import load_config, resolve_repo_path
from launch_comfy import launch

NODE = Path(__file__).with_name("h3_checkpoint_node.py").resolve()


def model_configs(cfg):
    """ComfyUI reads an implicit YAML in addition to --extra-model-paths-config."""
    model_paths = resolve_repo_path(cfg["extra_model_paths"]).resolve(strict=True)
    implicit = Path(cfg["comfyui_root"]).resolve() / "extra_model_paths.yaml"
    configs = [model_paths] + ([implicit] if implicit.is_file() else [])
    for path in configs:
        paths = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if not isinstance(paths, dict) or any(
            section is not None and (not isinstance(section, dict) or "custom_nodes" in section)
            for section in paths.values()
        ):
            raise ValueError(f"Checkpoint server requires model-only paths, check {path}")
    return configs


def isolated_args(cfg, runtime):
    # The new base is exclusive to this invocation. The installed model
    # directory remains available, but the installed custom_nodes is not.
    model_configs(cfg)
    base = runtime.resolve() / "server"
    base.mkdir(exist_ok=False)
    custom = base / "custom_nodes"
    custom.mkdir()
    shutil.copyfile(NODE, custom / NODE.name)
    return ("--base-directory", str(base), "--models-directory",
            str(Path(cfg["comfyui_root"]).resolve() / "models"), "--whitelist-custom-nodes", NODE.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--runtime-dir", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_config()
    args.extra_model_paths = resolve_repo_path(cfg["extra_model_paths"])
    args.reserve_vram, args.pytorch_attention = "1.5", False
    launch(args, cfg, isolated_args(cfg, args.runtime_dir))


if __name__ == "__main__":
    main()
