"""Offline continuity, cut and production-cost review from an ordered shot list."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from composite_layers import inspect_video, transfer_tables
from qa_media import _load_font, file_hash, frames_from, write_json
from summarize_run import summarize


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def time_value(s):
    if s is not None and (type(s) not in (float, int) or not math.isfinite(s) or s <= 0):
        raise ValueError("Invalid elapsed time")
    return s


def source(root, row, *, rejected=False):
    keys = [k for k in ("file", "run", "checkpoint") if k in row]
    if len(keys) != 1:
        raise ValueError("Specify exactly one file, run or checkpoint")
    key, = keys
    path = (root / row[key]).resolve(strict=True)
    item = {"kind": key, "source": str(path)}
    if key == "run":
        report = summarize(path)
        output = report["outputs"].get("28", {})
        item.update(elapsed_s=time_value(report["elapsed_s"]), config=report["config"],
                    peak_mib=report["whole_card_peak_mib"], status=report["status"],
                    stages=report["stages"], prompt_id=report["prompt_id"])
        if rejected:
            return item
        if (output.get("status") != "ok" or report["status"] != "execution_success"
                or not output.get("original")):
            raise ValueError(f"No complete native second pass: {path}")
        path = Path(output["original"])
        if file_hash(path) != output["sha256"]:
            raise ValueError("Raw artifact and recorded export differ")
    elif key == "checkpoint":
        parts = {}
        for stage, name in (("preview", "preview.mp4"), ("resume", "final.mp4")):
            record = path / stage / "result.json"
            if rejected and stage == "resume" and not record.exists():
                break
            entry = read(record)
            if file_hash(path / name) != entry["sha256"]:
                raise ValueError(f"Changed checkpoint video: {path / name}")
            parts[stage] = time_value(entry["elapsed_s"])
        item.update(elapsed_s=sum(parts.values()) if all(parts.values()) else None, stages=parts)
        path = path / "final.mp4"
    else:
        item["elapsed_s"] = time_value(row.get("elapsed_s"))
    if not rejected:
        item.update(file=str(path), sha256=file_hash(path))
    return item


def references(root, row):
    versions = dict(row.get("assets", {}))
    if any(not isinstance(v, str) or not v for v in versions.values()):
        raise ValueError("Use a nonempty asset revision string per actor")
    ref = row.get("reference")
    evidence = {}
    if "selection" in row:
        path = (root / row["selection"]).resolve(strict=True)
        selection = read(path)
        proof = read(path.with_name("previs.json"))
        if proof.get("selection_sha256") != file_hash(path) or selection["source"]["shot"] != row["id"]:
            raise ValueError("Selection or shot ID changed")
        for actor, info in selection["source"].get("assets", {}).items():
            rev = info["asset"] + "@" + info["sha256"]
            if versions.setdefault(actor, rev) != rev:
                raise ValueError("Asset revision conflicts with selected keyframes")
        if not versions and "library" in selection["source"]:
            versions["library"] = selection["source"]["library"]
        for tag, frame in selection["frames"].items():
            if file_hash(path.parent / frame["out"]) != frame["sha256"]:
                raise ValueError(f"Changed selected image: {tag}")
        evidence.update(selection=selection, selection_sha256=file_hash(path))
        frames = selection["frames"]
        ref = ref or path.parent / frames.get("mid", frames["start"])["out"]
    if not ref and "run" in row:
        run = root / row["run"]
        plan = run / "preflight.json"
        if plan.is_file():
            images = read(plan).get("images", {})
            first = images.get("first", {})
            node = read(run / "workflow-api.json").get("30", {})
            staged = node.get("inputs", {}).get("image")
            if first and staged:
                source = (run.parent / "input").resolve()
                candidate = (source / staged).resolve()
                if (candidate.is_relative_to(source) and candidate.is_file()
                        and file_hash(candidate) == first["sha256"]):
                    ref = candidate
                    evidence["reference_kind"] = "archived_first_guide"
    if ref:
        path = (root / ref).resolve(strict=True)
        evidence.update(reference=str(path), reference_sha256=file_hash(path))
    return versions, evidence


def roi_box(box, size):
    if (not isinstance(box, list) or len(box) != 4
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in box)
            or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError("Expected normalized [left, top, right, bottom]")
    bounds = tuple(round(v * d) for v, d in zip(box, size * 2))
    if bounds[0] == bounds[2] or bounds[1] == bounds[3]:
        raise ValueError("Empty pixel crop")
    return bounds


def tone(images, transfer):
    # Linear-light per-channel percentiles, omitting black borders and clipped pixels.
    table = transfer_tables(transfer)[0]
    samples = []
    for image in images:
        rgb = np.asarray(image.resize((192, 108), Image.Resampling.BOX))
        valid = (rgb.max(axis=2) > 8) & (rgb.max(axis=2) < 250)
        if valid.mean() < .2:
            return None
        samples.append(np.percentile(table[rgb[valid]], [10, 50, 90], axis=0))
    return np.median(samples, axis=0)


def match_layer(anchor, current, start, stop):
    # Restrict to small corrections, one fixed RGB transform for the whole cut.
    if anchor is None or current is None:
        return None
    a, b = anchor[2] - anchor[0], current[2] - current[0]
    if min(*a, *b) < .015:
        return None
    gain = np.clip(np.sqrt(a / b), .82, 1.22)
    lift = np.clip((anchor[1] - gain * current[1]) * .5, -.015, .015)
    return {"type": "match", "gain": gain.round(5).tolist(), "lift": lift.round(5).tolist(),
            "start_frame": start, "end_frame": stop}


def draw_row(board, y, shot, images, ref):
    draw = ImageDraw.Draw(board)
    font, small = _load_font(18), _load_font(15)
    text = f"{shot['id']}   {shot['scene']}     {shot['used_seconds']:.2f}s   /   {shot['fps']} fps"
    draw.text((14, y + 5), text, fill="#ffffff", font=font)
    flags = "  ·  ".join(shot["flags"]) or "无自动提示，仍需复核"
    draw.text((600, y + 6), flags, fill="#f7be83" if shot["flags"] else "#90c9c0", font=small)
    tiles = [(ref, "参考图" if ref else "未指定参考图")]
    tiles += [(image, f"{tag}   F{n}") for image, n, tag in
              zip(images, shot["marks"], ("入点", "中间", "出点前"))]
    if "subject_roi" in shot:
        tiles.append((images[1].crop(roi_box(shot["subject_roi"], images[1].size)), "主体局部 · 中间帧"))
    for i, (im, label) in enumerate(tiles):
        x = 12 + i * 324
        draw.text((x, y + 224), label, font=small, fill="#c6cfdb")
        if im is not None:
            thumb = ImageOps.contain(im, (318, 184), Image.Resampling.LANCZOS)
            board.paste(thumb, (x + (318-thumb.width)//2, y + 35 + (184-thumb.height)//2))


def review(manifest, dest):
    data = read(manifest)
    root = manifest.resolve().parent
    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    rows = data["shots"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty shot list")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or any(not isinstance(k, str) or not k.strip() for k in ids):
        raise ValueError("Use distinct, nonempty shot IDs")
    versions, anchors, costs, seen = {}, {}, [], set()
    reasons, records, pages = Counter(), [], []
    width = 1640 if any("subject_roi" in row for row in rows) else 1316
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "review"
        out.mkdir()
        for i, row in enumerate(rows):
            if i % 6 == 0:
                board = Image.new("RGB", (width, 258 * min(6, len(rows) - i)), "#111a25")
            shot = source(root, row)
            path = Path(shot["file"])
            video = inspect_video(path)
            start, stop = row.get("in", 0), row.get("out", video.frames)
            if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= video.frames:
                raise ValueError(f"Bad half-open frame range: {row['id']}")
            scene = row.get("scene", "")
            if not isinstance(scene, str):
                raise ValueError("Scene must be a string")
            marks = [start, (start+stop)//2, stop-1]
            frames = frames_from(path, sorted(set(marks)))
            images = [frames[m] for m in marks]
            assets, evidence = references(root, row)
            flags = []
            for actor, revision in assets.items():
                if actor in versions and versions[actor] != revision:
                    flags.append(f"{actor} 版本变化")
                versions[actor] = revision
            if "subject_roi" in row:
                shot["subject_roi"] = row["subject_roi"]
            if "color_roi" in row:
                shot["color_roi"] = row["color_roi"]
                box = roi_box(shot["color_roi"], video.size)
                samples = [image.crop(box) for image in images]
            else:
                samples = images
            medians = []
            for sample in samples:
                small = np.asarray(sample.resize((128, 72))).astype(float)
                medians.append(round(float(np.median(small @ [.2126, .7152, .0722])), 1))
            shot["sample_luma_8bit"] = medians
            if max(medians) - min(medians) > 30:
                flags.append("镜内亮度变化")
            q = tone(samples, video.transfer)
            if q is None:
                flags.append("有效亮度样本不足")
            else:
                shot["linear_rgb_p10_p50_p90"] = q.round(5).tolist()
                if scene:
                    anchor_id, anchor = anchors.setdefault(scene, (row["id"], q))
                    if anchor_id != row["id"]:
                        delta = q[1] - anchor[1]
                        shot.update(anchor=anchor_id, median_delta=delta.round(5).tolist())
                        if abs(delta @ [.2126, .7152, .0722]) > .04:
                            flags.append("亮度差")
                        if np.ptp(delta) > .035:
                            flags.append("色偏")
                        layer = match_layer(anchor, q, start, stop)
                        if layer:
                            shot["optional_match"] = f"match-{i+1:03d}.json"
                            write_json(out / shot["optional_match"], {"layers": [layer]})
                        else:
                            flags.append("动态范围不足")
            rejected = []
            for lost in row.get("rejected", []):
                reason = lost["reason"].strip()
                if not reason:
                    raise ValueError("Rejected takes need a reason")
                reasons[reason] += 1
                rejected.append({"reason": reason, **source(root, lost, rejected=True)})
            for take in [shot, *rejected]:
                key = take["source"]
                if key in seen:
                    raise ValueError(f"Repeated take would double count cost: {key}")
                seen.add(key)
                costs.append(take["elapsed_s"])
            shot.update(id=row["id"], scene=scene, assets=assets, flags=flags, rejected=rejected,
                        fps=str(video.fps), frames=video.frames, size=video.size, marks=marks,
                        used_seconds=float((stop-start)/video.fps), **{"in": start, "out": stop}, **evidence)
            ref = None
            if "reference" in shot:
                with Image.open(shot["reference"]) as image:
                    ref = ImageOps.exif_transpose(image).convert("RGB")
            draw_row(board, (i % 6)*258, shot, images, ref)
            records.append(shot)
            if i % 6 == 5 or i == len(rows) - 1:
                pages.append(f"contact-{len(pages)+1:02d}.jpg")
                board.save(out / pages[-1], quality=94, subsampling=0)
        seconds = sum(s["used_seconds"] for s in records)
        known = [v for v in costs if v is not None]
        stats = dict(shots=len(rows), attempts=len(costs), rejected=len(costs)-len(rows),
                     reasons=dict(reasons), timed_attempts=len(known), known_elapsed_s=round(sum(known), 3),
                     used_seconds=round(seconds, 4), elapsed_per_used_second=(
                         round(sum(known)/seconds, 3) if len(known) == len(costs) else None))
        write_json(out / "review.json", dict(summary=stats, shots=records, pages=pages,
                                            manifest_sha256=file_hash(manifest)))
        if dest.exists():
            raise FileExistsError(dest)
        out.rename(dest)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(review(args.manifest, args.out_dir), ensure_ascii=False, indent=2))
