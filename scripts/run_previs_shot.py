"""Stage a single shot through Blender, Flux2 and H3 with reviewable handoffs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from blender_previs import guide_indices, read_scene, selected_shots, shot_keyframes
from h3_preflight import sha256
from run_two_pass import write_json


def grouped(jobs: list[dict]) -> dict[str, list[dict]]:
    result = {}
    for job in jobs:
        tag = Path(job["whitebox"]).stem.rsplit("_", 2)[-2]
        result.setdefault(tag, []).append(job)
    return result


def previs_sheet(root: Path, shot_id: str, indices: dict, masks: list[str]):
    """CPU preview of the same camera states that will guide both samplers."""
    from PIL import ImageOps
    channels = [("whitebox", "Cycles CPU"), ("depth", "Depth (mist)")]
    channels.extend((f"mask_{aid}", f"Visible mask / {aid}") for aid in masks)
    w, h = 448, 260
    sheet = Image.new("RGB", (w * len(indices), (h + 28) * len(channels)), "#141922")
    draw = ImageDraw.Draw(sheet)
    for col, (tag, frame) in enumerate(indices.items()):
        for row, (channel, label) in enumerate(channels):
            x, y = col * w, row * (h + 28)
            draw.text((x + 6, y + 6), f"{tag.upper()}  F{frame}  {frame / 24:.2f}s    {label}",
                      fill="#9ce2d6" if row == 0 else "#d6dfec")
            with Image.open(root / f"{shot_id}_{tag}_{channel}.png") as source:
                tile = ImageOps.contain(source, (w - 6, h - 6))
                sheet.paste(tile, (x + (w - tile.width) // 2, y + 28 + (h - tile.height) // 2))
    sheet.save(root / "previs-contact.png")


def framing_sheet(root: Path, jobs: list[dict], name="framing.png"):
    """Place the whitebox beside the corresponding candidates, up to three per row."""
    from PIL import ImageOps
    rows = [(tag, group[i:i + 3]) for tag, group in grouped(jobs).items()
            for i in range(0, len(group), 3)]
    width, height = 560, 336
    columns = 1 + max(len(group) for _, group in rows)
    sheet = Image.new("RGB", (width * columns, (height + 28) * len(rows)), "#141922")
    draw = ImageDraw.Draw(sheet)
    for i, (tag, group) in enumerate(rows):
        y = (height + 28) * i
        cells = [(group[0]["whitebox"], "Blender")]
        cells.extend((job["out"], f"Flux2   seed {job['seed']}") for job in group)
        for col, (path, label) in enumerate(cells):
            with Image.open(path) as img:
                tile = ImageOps.contain(img, (width - 6, height - 6))
                sheet.paste(tile, (width * col + (width - tile.width) // 2, y + 28 + (height - tile.height) // 2))
            draw.text((width * col + 8, y + 5), f"{tag.upper()}   {label}", fill="white")
    sheet.save(root / name)


def invoke(name: str, *args, dry_run: bool):
    cmd = [sys.executable, "-X", "utf8", str(SCRIPT_DIR / name), *map(str, args)]
    # Keep progress, preflight results and errors visible when Python is embedded.
    subprocess.run(cmd + (["--dry-run"] if dry_run else []), check=True,
                   stdout=sys.stdout, stderr=sys.stderr,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def check_images(paths: list[Path], size: list[int]) -> dict[str, str]:
    hashes = {}
    for path in paths:
        with Image.open(path) as img:
            if list(img.size) != size:
                raise ValueError(f"{path}: expected {size}, got {img.size}")
            img.load()
        hashes[path.name] = sha256(path)
    return hashes


def view_refs(requests: dict, actors: dict, assets: dict, library: Path | None):
    refs, descriptions, views = [], [], {}
    for aid, view_name in requests.items():
        if aid not in actors or not library:
            raise ValueError(f"Unknown reference actor or missing asset_library: {aid}")
        asset = assets.get(actors[aid].get("asset"), {})
        view = asset.get("views", {}).get(view_name)
        if not view or not (view.get("image") or view.get("description")):
            raise ValueError(f"Unknown or empty asset view: {aid}/{view_name}")
        views[aid] = {"view": view_name}
        if view.get("image"):
            path = (library.parent / view["image"]).resolve(strict=True)
            digest = sha256(path)
            if view.get("sha256") and digest != view["sha256"]:
                raise ValueError(f"Asset image hash mismatch: {aid}/{view_name}")
            with Image.open(path) as image:
                image.verify()
            refs.append(path)
            views[aid].update(image=str(path), sha256=digest)
        if view.get("description"):
            descriptions.append(view["description"])
    return refs, descriptions, views


def prepare(spec_path: Path, shot_id: str, root: Path) -> tuple[dict, list[dict], dict]:
    spec, assets, library = read_scene(spec_path)
    if not all(re.fullmatch(r"[\w-]+", x) for x in (spec.get("scene_id", "scene"), shot_id)):
        raise ValueError("Scene and shot IDs must use letters, digits, underscores or hyphens")
    matches = selected_shots(spec, [shot_id])
    if len(matches) != 1:
        raise ValueError(f"Duplicate shot ID: {shot_id}")
    shot = matches[0]
    flux, h3 = shot["flux"], shot["h3"]
    for size in (h3["pass1"], h3["pass2"]):
        if len(size) != 2 or any(not isinstance(d, int) or d <= 0 or d % 32 for d in size):
            raise ValueError("H3 dimensions must be positive multiples of 32")
    if (type(h3["frames"]) is not int or not 5 <= h3["frames"] <= 3600
            or h3["frames"] % 17 != 5 or not 0 < h3["denoise"] <= 1):
        raise ValueError("Expected 17k+5 frames in 5..3600 and 0 < denoise <= 1")
    if not all(tag + ":" in h3["prompt"] for tag in (
        "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music",
    )):
        raise ValueError("Expected all three H3 prompt sections")
    refs = [(spec_path.parent / p).resolve(strict=True) for p in flux.get("refs", [])]
    actors = {a["id"]: a for a in spec.get("actors", [])}
    if "seeds" in flux and "seed" in flux:
        raise ValueError("Choose flux.seed or flux.seeds, not both")
    seeds = flux["seeds"] if "seeds" in flux else [int(flux["seed"])]
    if (not isinstance(seeds, list) or not seeds or
            any(type(s) is not int or not 0 <= s < 2**64 for s in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError("Expected distinct unsigned 64-bit candidate seeds")
    tags = [tag for tag, _, _ in shot_keyframes(shot, actors)]
    indices = guide_indices(shot, tags)
    if set(flux.get("views", {})) - set(tags):
        raise ValueError("flux.views contains an unused frame")
    source = {"shot": shot_id, "spec": sha256(spec_path), "refs": [sha256(p) for p in refs]}
    if library:
        source["library"] = sha256(library)
        source["assets"] = {}
        for aid, actor in actors.items():
            if "asset" in actor:
                key = actor["asset"]
                canonical = json.dumps(assets[key], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                source["assets"][aid] = {"asset": key, "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
                                         "views": {}}
    if spec.get("mask_actors"):
        source["mask_actors"] = spec["mask_actors"]
    if "mid" in indices:
        source["mid_frame_idx"] = indices["mid"]
    jobs = []
    for tag in tags:
        extra, descriptions, views = view_refs(flux.get("views", {}).get(tag, {}), actors, assets, library)
        for aid, view in views.items():
            source["assets"][aid]["views"][tag] = view
            if "sha256" in view:
                source["refs"].append(view["sha256"])
        prefix = f"{shot_id}_{tag}"
        for seed in seeds:
            name = prefix if len(seeds) == 1 else f"{prefix}_s{seed}"
            jobs.append({
                "name": name, "whitebox": str(root / f"{prefix}_whitebox.png"),
                "refs": list(map(str, refs + extra)),
                "prompt": " ".join([flux["subject"], *descriptions, flux[tag]]),
                "seed": seed, "out": str(root / f"{name}_keyframe.png"),
            })
    return h3, jobs, source


def choose(jobs: list[dict], picks: list[str]) -> list[dict]:
    groups = grouped(jobs)
    by_tag = {}
    for item in picks:
        tag, sep, value = item.partition("=")
        if not sep or tag not in groups or tag in by_tag or not value.isdecimal():
            raise ValueError(f"Invalid or repeated pick {item!r}. Use start=SEED mid=SEED end=SEED")
        matches = [job for job in groups[tag] if job["seed"] == int(value)]
        if len(matches) != 1:
            raise ValueError(f"Unknown seed for {tag}: {value}")
        by_tag[tag] = matches[0]
    missing = [tag for tag in groups if tag not in by_tag]
    if missing:
        raise ValueError(f"Missing --pick for {', '.join(missing)}")
    return [by_tag[tag] for tag in groups]


def selection_record(jobs: list[dict], saved: dict) -> dict:
    return {"source": saved["source"], "frames": {
        tag: {"seed": group[0]["seed"], "out": group[0]["out"],
              "sha256": saved["keyframes"][Path(group[0]["out"]).name]}
        for tag, group in grouped(jobs).items()}}


def run_stage(spec_path: Path, shot_id: str, root: Path, stage: str, dry_run: bool, picks=None, *, no_knowledge=False):
    if picks and stage != "select":
        raise ValueError("--pick is only valid with --stage select")
    h3, jobs, source = prepare(spec_path, shot_id, root)
    width, height = h3["pass2"]
    dimensions = ["--width", width, "--height", height]
    plan = root / "previs.json"
    job_file = root / "flux-jobs.json"
    prompt_file = root / "h3.txt"
    groups = grouped(jobs)
    whiteboxes = [Path(group[0]["whitebox"]) for group in groups.values()]
    aux = [root / f"{shot_id}_{tag}_{suffix}.png" for tag in groups
           for suffix in ["depth", *["mask_" + aid for aid in source.get("mask_actors", [])]]]
    keyframes = [Path(j["out"]) for j in jobs]
    if stage == "previs":
        if not dry_run:
            root.mkdir(parents=True, exist_ok=False)
        invoke("blender_previs.py", "--spec", spec_path, "--only", shot_id, "--out-dir", root,
               "--engine", "cycles_cpu", *dimensions, dry_run=dry_run)
        if dry_run:
            return
        report = json.loads((root / "blender_render_report.json").read_text(encoding="utf-8"))
        if [s["id"] for s in report["shots"]] != [shot_id]:
            raise ValueError("Blender did not render the requested shot")
        aux_hashes = check_images(aux, h3["pass2"])
        if report["shots"][0].get("guide_indices"):
            previs_sheet(root, shot_id, report["shots"][0]["guide_indices"], source.get("mask_actors", []))
        write_json(job_file, jobs)
        prompt_file.write_text(h3["prompt"], encoding="utf-8")
        write_json(plan, {"source": source, "whiteboxes": check_images(whiteboxes, h3["pass2"]),
                          "auxiliary": aux_hashes})
        return

    saved = json.loads(plan.read_text(encoding="utf-8"))
    # Earlier plans already pin the whole library and each image, but lack per-actor metadata.
    comparable = source if "assets" in saved["source"] else {k: v for k, v in source.items() if k != "assets"}
    if (saved["source"] != comparable or saved["whiteboxes"] != check_images(whiteboxes, h3["pass2"])
            or ("auxiliary" in saved and saved["auxiliary"] != check_images(aux, h3["pass2"]))):
        raise ValueError("Shot, references or Blender frames changed. Start a fresh previs directory.")
    if json.loads(job_file.read_text(encoding="utf-8")) != jobs:
        raise ValueError("Flux jobs no longer match the selected shot")
    if stage == "keyframes":
        if not dry_run and saved.get("keyframes"):
            if saved["keyframes"] != check_images(keyframes, h3["pass2"]):
                raise ValueError("Keyframes changed. Start a fresh previs directory.")
            if not (root / "framing.png").is_file():
                framing_sheet(root, jobs)
            print(json.dumps({"skipped": True, "stage": stage, "shot": shot_id}))
            return
        invoke("render_flux2_from_previs.py", "--jobs", job_file, *dimensions, dry_run=dry_run)
        if not dry_run:
            if prepare(spec_path, shot_id, root) != (h3, jobs, source):
                raise ValueError("Shot or references changed during the queue wait")
            hashes = check_images(keyframes, h3["pass2"])
            current = json.loads(plan.read_text(encoding="utf-8"))
            if current != saved:
                if current.get("source") == source and current.get("keyframes") == hashes:
                    return  # Another client finished this batch and may have selected images.
                raise ValueError("Previs plan changed during the queue wait")
            saved.update(source=source, keyframes=hashes)
            framing_sheet(root, jobs)
            write_json(plan, saved)
        return

    if not saved.get("keyframes") or saved["keyframes"] != check_images(keyframes, h3["pass2"]):
        raise ValueError("Run the keyframes stage first and review its unchanged outputs")
    selection = root / "selection.json"
    output = root / f"{shot_id}.mp4"
    checkpoint = root / "checkpoint"
    if stage == "select":
        selected = choose(jobs, picks or [])
        saved["source"] = source
        record = selection_record(selected, saved)
        if not dry_run:
            if output.exists() or output.with_suffix(".pass1.mp4").exists() or checkpoint.exists():
                raise FileExistsError("Cannot change keyframes after video generation has started")
            write_json(selection, record)
            saved["selection_sha256"] = sha256(selection)
            framing_sheet(root, selected, name="selected.png")
            write_json(plan, saved)
        print(json.dumps({"dry_run": dry_run, **record}, ensure_ascii=False, indent=2))
        return
    if len(jobs) > len(groups) or "selection_sha256" in saved:
        if not saved.get("selection_sha256"):
            raise ValueError("Review framing.png and run --stage select --pick before generating video")
        if sha256(selection) != saved["selection_sha256"]:
            raise ValueError("Selection changed. Repeat --stage select")
        record = json.loads(selection.read_text(encoding="utf-8"))
        selected = choose(jobs, [f"{tag}={pick['seed']}" for tag, pick in record["frames"].items()])
        if record != selection_record(selected, saved):
            raise ValueError("Selection does not match this take")
        groups = grouped(selected)
    if prompt_file.read_text(encoding="utf-8") != h3["prompt"]:
        raise ValueError("H3 prompt differs from the shot specification")
    paths = {tag: Path(group[0]["out"]) for tag, group in groups.items()}
    guides = ["--first-frame", paths["start"]]
    if "mid" in paths:
        guides.extend(["--mid-frame", paths["mid"], "--mid-frame-idx", source["mid_frame_idx"]])
    if "end" in paths:
        guides.extend(["--last-frame", paths["end"]])
    if stage == "video":
        if not dry_run and checkpoint.exists():
            raise FileExistsError("Staged generation has started. Use --stage resume or a fresh take.")
        # The video runner owns the full graph + file receipt. It verifies a retry before queueing.
        entry = ["run_two_pass_fl2va.py", "--out", output, "--review-motion"]
    elif stage in ("preview", "resume"):
        if not dry_run and (output.exists() or output.with_suffix(".pass1.mp4").exists()):
            raise FileExistsError("Video output exists. Use a fresh directory for a new take.")
        entry = ["run_staged_h3.py", "--stage", stage, "--checkpoint-dir", checkpoint]
    else:
        raise ValueError(f"Unknown stage: {stage}")
    if no_knowledge:
        entry.append("--no-knowledge")
    invoke(*entry, *guides, "--prompt-file", prompt_file,
           "--pass1-width", h3["pass1"][0], "--pass1-height", h3["pass1"][1],
           *dimensions, "--frames", h3["frames"], "--denoise", h3["denoise"], "--seed1", h3["seed1"],
           "--seed2", h3["seed2"], "--recipe", h3.get("recipe", "turbo"), dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--shot", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("previs", "keyframes", "select", "video", "preview", "resume"), default="previs",
                        help="Run only this stage. The default is Blender Cycles CPU.")
    parser.add_argument("--pick", nargs="+", metavar="TAG=SEED", help="Select one candidate per guide")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-knowledge", action="store_true", help="Replay H3 without automatic knowledge direction")
    args = parser.parse_args()
    try:
        run_stage(args.spec.resolve(strict=True), args.shot, args.out_dir.resolve(), args.stage, args.dry_run,
                  args.pick, no_knowledge=args.no_knowledge)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
