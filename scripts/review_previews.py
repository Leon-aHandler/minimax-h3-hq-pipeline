"""Blind review of historical H3 previews and measured downstream time bounds. CPU only."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h3_preflight import sha256
from qa_media import _load_font, frames_from
from run_two_pass import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _artifact(raw, node):
    items = [item for entries in node.values() if isinstance(entries, list)
             for item in entries if isinstance(item, dict) and item.get("filename", "").endswith(".mp4")]
    if len(items) != 1:
        raise ValueError("Expected one native MP4 per pass. Check that Pass 1 was retained.")
    item = items[0]
    path = (raw / item.get("subfolder", "") / item["filename"]).resolve(strict=True)
    if not path.is_relative_to(raw) or not path.is_file():
        raise ValueError("H3 artifact must be a file inside raw/")
    meta = item["metadata"]
    dims = [int(meta["width"]), int(meta["height"])]
    count = int(meta["frame_count"])
    if not 1 <= count <= 3600 or float(meta["fps"]) != 24 or min(dims) < 1:
        raise ValueError("Expected an H3 clip at 24 fps")
    return dict(path=str(path), sha256=sha256(path), size=dims, frames=count)


def tail_seconds(events, elapsed):
    """Return None on incomplete or ambiguous timing. Never infer missing time from MP4 dates."""
    marks = []
    for event, node in (("executed", "14"), ("executing", "25"), ("execution_success", None)):
        hits = [row for row in events if row.get("event") == event and row.get("data", {}).get("node") == node]
        if len(hits) != 1:
            return None
        marks.append(hits[0])
    prompts = {row.get("data", {}).get("prompt_id") for row in marks}
    if len(prompts) != 1 or not all(prompts):
        return None
    try:
        start, second, end = (float(row["monotonic_s"]) for row in marks)
    except (KeyError, ValueError, TypeError):
        return None
    if not start <= second < end or not 0 < end - start <= elapsed:
        return None
    return end - start


def record(run):
    history, result = read(run / "history.json"), read(run / "result.json")
    if not history["status"]["completed"]:
        raise ValueError("Run was not completed")
    elapsed = float(result["elapsed_s"])
    if elapsed <= 0 or not math.isfinite(elapsed):
        raise ValueError("Expected positive end-to-end elapsed_s")
    raw = (run.parent / "raw").resolve(strict=True)
    p1, p2 = (_artifact(raw, history["outputs"].get(node, {})) for node in ("14", "28"))
    if p1["frames"] != p2["frames"] or p1["path"] == p2["path"]:
        raise ValueError("Expected distinct raw clips with the same frame count")
    events = run / "events.jsonl"
    rows = ([json.loads(line) for line in events.read_text(encoding="utf-8").splitlines() if line.strip()]
            if events.is_file() else [])
    return dict(run=str(run), preview=p1, final=p2, elapsed_s=elapsed, tail_s=tail_seconds(rows, elapsed))


def _sheet(clip, label, target):
    path = Path(clip["path"])
    if sha256(path) != clip["sha256"]:
        raise ValueError(f"Media changed since preparation for {label}")
    w, h = clip["size"]
    if h > w:
        cols, width, height = 6, 236, 416
    else:
        cols, width, height = 4, 368, min(368, 2 * round(184 * h / w))
    count = clip["frames"]
    marks = sorted({round(i * (count - 1) / 11) for i in range(12)})
    board = Image.new("RGB", (cols * width, math.ceil(len(marks) / cols) * (height + 28)), "#121722")
    draw = ImageDraw.Draw(board)
    font = _load_font(14)
    for i, (n, frame) in enumerate(frames_from(path, marks, (width, max(height, 2))).items()):
        x, y = i % cols * width, i // cols * (height + 28)
        board.paste(frame, (x, y))
        draw.text((x + 8, y + height + 4), f"{label}     F{n:03d}     {n / 24:.3f}s", fill="#f4f2e9", font=font)
    # Only rendered RGB pixels and anonymous labels, no MP4 metadata or original filename.
    board.save(target, quality=93, subsampling=0)


def gallery(batch, out, side):
    target = out / ("blind" if side == "preview" else "revealed")
    if target.exists():
        raise FileExistsError(f"Will not overwrite ratings in {target}")
    with TemporaryDirectory(dir=out) as temp:
        folder = Path(temp) / "review"
        folder.mkdir()
        elements = []
        with (folder / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            csv_out = csv.writer(stream)
            csv_out.writerow(["id", side + "_keep", "reason"])
            for item in sorted(batch, key=lambda x: x[side + "_id"]):
                key = item[side + "_id"]
                _sheet(item[side], key, folder / f"{key}.jpg")
                csv_out.writerow([key, "", ""])
                elements.append(f'<section><h2>{key}</h2><img src="{key}.jpg" loading="lazy" alt="{key}"></section>')
        title = "一采盲审" if side == "preview" else "二采复核"
        html = (f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title>'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<style>body{background:#10141c;color:#eee;font:16px system-ui;max-width:1500px;margin:auto;'
                'padding:16px}section{margin:40px 0}img{width:100%}a{color:#9ad2ff}</style>'
                f'<h1>{title}</h1><p>请在同目录的 <a href="ratings.csv">ratings.csv</a> 按编号填写。'
                '1 保留，0 淘汰，? 或空白表示无法判断。抽帧仅供初筛。</p>'
                + "\n".join(elements) + "</html>")
        (folder / "index.html").write_text(html, encoding="utf-8")
        folder.rename(target)


def ratings(path, keys, side):
    column = side + "_keep"
    answers = {"1": True, "0": False, "?": None, "": None}
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = csv.DictReader(fp)
        if rows.fieldnames != ["id", column, "reason"]:
            raise ValueError(f"Expected id,{column},reason in {path}")
        for row in rows:
            key = row["id"]
            choice = (row[column] or "").strip()
            if key in values or key not in keys or choice not in answers or None in row or row["reason"] is None:
                raise ValueError(f"Invalid rating or duplicate ID at line {rows.line_num} in {path}")
            values[key] = dict(keep=answers[choice], reason=row["reason"].strip())
    if values.keys() != keys:
        raise ValueError("Missing review IDs. Keep unanswered rows and use ? or blank.")
    return values


def _ratio(part, total):
    return round(part / total, 6) if total else None


def summarize(batch):
    """Unknown outcomes never count as accepted or discarded. Times are per attempt."""
    timed = [r for r in batch if r["tail_s"] is not None]
    preview_unknown = sum(r.get("preview_keep") is None for r in batch)
    final_unknown = sum(r.get("final_keep") is None for r in batch)
    elapsed = sum(r["elapsed_s"] for r in batch)
    tail = sum(r["tail_s"] for r in timed)
    paired = [r for r in batch if r.get("preview_keep") is not None and r.get("final_keep") is not None]
    rejected = [r for r in paired if not r["preview_keep"]]
    final_keep = [r for r in paired if r["final_keep"]]
    lost = [r for r in rejected if r["final_keep"]]
    reviewed_timed = [r for r in paired if r["tail_s"] is not None]
    known_reject = [r for r in timed if r.get("preview_keep") is False]
    correct = [r for r in reviewed_timed if not r["preview_keep"] and not r["final_keep"]]
    safe = sum(r["tail_s"] for r in correct)
    return dict(
        runs=len(batch), elapsed_s=round(elapsed, 3), valid_timings=len(timed),
        timing_coverage=_ratio(len(timed), len(batch)), all_timed_tail_s=round(tail, 3) if timed else None,
        mean_timed_tail_s=round(tail / len(timed), 3) if timed else None,
        tail_share_on_timed_runs=_ratio(tail, sum(r["elapsed_s"] for r in timed)),
        preview_unknown=preview_unknown, preview_unknown_share=_ratio(preview_unknown, len(batch)),
        final_unknown=final_unknown, final_unknown_share=_ratio(final_unknown, len(batch)),
        paired=len(paired), paired_coverage=_ratio(len(paired), len(batch)),
        paired_and_timed_coverage=_ratio(len(reviewed_timed), len(batch)),
        paired_preview_rejected=len(rejected), paired_final_kept=len(final_keep), false_rejections=len(lost),
        false_rejection_rate=_ratio(len(lost), len(final_keep)), false_share_of_rejects=_ratio(len(lost), len(rejected)),
        preview_rejected_timed=len(known_reject),
        preview_rejected_tail_s=round(sum(r["tail_s"] for r in known_reject), 3) if known_reject else None,
        confirmed_rejects_timed=len(correct),
        confirmed_upper_s=round(safe, 3) if reviewed_timed else None,
        confirmed_upper_share_on_paired_timed=_ratio(safe, sum(r["elapsed_s"] for r in reviewed_timed)),
        confirmed_upper_share_of_batch=_ratio(safe, elapsed) if reviewed_timed else None,
    )


def prepare(runs, out):
    runs = [path.resolve(strict=True) for path in runs]
    if len(set(runs)) != len(runs) or not runs:
        raise ValueError("Expected distinct completed FL2VA run directories")
    if out.exists():
        raise FileExistsError("Prepare into a new directory to preserve prior ratings")
    batch = []
    for run in runs:
        try:
            batch.append(record(run))
        except (KeyError, ValueError, OSError) as e:
            raise ValueError(f"Cannot review {run}: {e}") from e
    for side in ("preview", "final"):
        secrets.SystemRandom().shuffle(batch)
        for n, item in enumerate(batch, 1):
            item[side + "_id"] = f"{side[0].upper()}{n:04d}"
    out.parent.mkdir(parents=True, exist_ok=True)
    timing = summarize(batch)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "batch"
        (folder / "private").mkdir(parents=True)
        write_json(folder / "private/batch.json", batch)
        write_json(folder / "private/timing.json", timing)
        gallery(batch, folder, "preview")
        folder.rename(out)
    return timing


def reveal(out):
    private = out / "private"
    batch = read(private / "batch.json")
    frozen = private / "preview-frozen.json"
    if (out / "revealed").exists():
        raise FileExistsError("The second pass is already revealed")
    if not frozen.exists():
        verdicts = ratings(out / "blind/ratings.csv", {r["preview_id"] for r in batch}, "preview")
        write_json(frozen, dict(batch_sha256=sha256(private / "batch.json"), ratings=verdicts))
    if read(frozen)["batch_sha256"] != sha256(private / "batch.json"):
        raise ValueError("Batch changed after preview review")
    gallery(batch, out, "final")
    return dict(revealed=len(batch))


def score(out):
    private = out / "private"
    batch = read(private / "batch.json")
    frozen = read(private / "preview-frozen.json")
    if frozen["batch_sha256"] != sha256(private / "batch.json"):
        raise ValueError("Batch changed after preview review")
    final = ratings(out / "revealed/ratings.csv", {r["final_id"] for r in batch}, "final")
    for row in batch:
        for side, verdicts in (("preview", frozen["ratings"]), ("final", final)):
            entry = verdicts[row[side + "_id"]]
            row.update({side + "_keep": entry["keep"], side + "_reason": entry["reason"]})
    report = summarize(batch)
    write_json(private / "paired.json", batch)
    write_json(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "reveal", "score"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--out-dir", type=Path, required=True)
        if name == "prepare":
            cmd.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if args.command == "prepare":
        report = prepare(args.runs, out)
    else:
        report = {"reveal": reveal, "score": score}[args.command](out)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
