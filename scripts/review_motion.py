"""CPU review cues for a single 24 fps H3 shot. These measurements cannot judge visual quality."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qa_media import FFPROBE, FPS, _load_font, ff, frames_from, run, write_json


GRID = (160, 96)


def _difference(a: Image.Image, b: Image.Image) -> float:
    return round(ImageStat.Stat(ImageChops.difference(a, b)).mean[0], 4)


def _measure(path: Path, count: int, work_dir: Path) -> dict:
    # ff() adds -xerror. Spool thumbnails to disk, reading just two at a time.
    # One extra output frame detects excess input without processing an unbounded file.
    stride = GRID[0] * GRID[1]
    with TemporaryDirectory(dir=work_dir) as tmp:
        raw = Path(tmp) / "luma.raw"
        ff("-threads", 2, "-i", path, "-map", "0:v:0", "-an", "-vf",
           f"scale={GRID[0]}:{GRID[1]}:flags=area", "-fps_mode", "passthrough",
           "-frames:v", count + 1, "-threads", 1, "-pix_fmt", "gray", "-f", "rawvideo", raw)
        if raw.stat().st_size != stride * count:
            raise ValueError(f"Expected exactly {count} decoded frames in {path}")
        rows, prev = [], None
        with raw.open("rb") as stream:
            for i in range(count):
                im = Image.frombytes("L", GRID, stream.read(stride))
                rows.append(dict(frame=i, time_s=round(i / FPS, 6),
                                 delta=None if prev is None else _difference(im, prev),
                                 detail=_difference(im, im.filter(ImageFilter.BoxBlur(1)))))
                prev = im

    info = json.loads(run(FFPROBE, "-v", "error", "-threads", 2, "-select_streams", "v:0",
                          "-show_entries", "stream=width,height:frame=best_effort_timestamp_time",
                          "-of", "json", path).stdout)
    pts = [float(f.get("best_effort_timestamp_time", "nan")) for f in info["frames"]]
    if len(pts) != count or not all(abs(t - pts[0] - i / FPS) <= 1e-5 for i, t in enumerate(pts)):
        raise ValueError(f"Expected regular {FPS} fps timestamps in {path}")
    v = info["streams"][0]
    return dict(path=str(path), size=[v["width"], v["height"]], per_frame=rows)


def _cues(track: str, rows: list[dict]) -> list[dict]:
    cues = []

    def mark(kind, first, last):
        cues.append(dict(track=track, kind=kind, frame=first, end_frame=last,
                         time_s=rows[first]["time_s"], end_time_s=rows[last]["time_s"]))

    # 8-bit luma units. Require both an absolute jump and an outlier against
    # nearby transitions, so sustained camera motion alone need not trigger it.
    for i in range(1, len(rows)):
        window = rows[max(1, i - 6):i] + rows[i + 1:i + 7]
        local = median(r["delta"] for r in window) if window else None
        rows[i]["local_median_delta"] = local
        if local is not None and rows[i]["delta"] >= max(20, 3.5 * local):
            mark("abrupt_change", i, i)

    def sustained(kind, flags, minimum, include_previous=False):
        start = None
        for i, flag in enumerate(flags + [False]):
            if flag and start is None:
                start = i
            if not flag and start is not None:
                if i - start >= minimum:
                    mark(kind, start - int(include_previous), i - 1)
                start = None

    # Use the sharpest three-frame median as reference to discount a single flash.
    detail = [r["detail"] for r in rows]
    reference = max((median(detail[i:i + 3]) for i in range(len(rows) - 2)), default=0)
    sustained("detail_drop", [d < reference * 0.45 for d in detail], 6)
    sustained("near_freeze", [False] + [r["delta"] < 0.30 for r in rows[1:]], 12, True)
    return cues


def _sheet(tracks, cues, marks, target):
    w, h = tracks["pass2"]["size"]
    scale = min(360 / w, 336 / h)
    width, height = max(256, 2 * round(w * scale / 2)), max(2, 2 * round(h * scale / 2))
    cols = 4 // len(tracks)
    board = Image.new("RGB", (4 * width, ((len(marks) + cols - 1) // cols) * (height + 28)), "#121722")
    draw, font = ImageDraw.Draw(board), _load_font(14)
    for panel, (name, track) in enumerate(tracks.items()):
        images = frames_from(Path(track["path"]), marks, (width, height))
        for i, n in enumerate(marks):
            x, y = (i % cols * len(tracks) + panel) * width, i // cols * (height + 28)
            board.paste(images[n], (x, y))
            kind = next((c["kind"] for c in cues
                         if c["track"] == name and c["frame"] <= n <= c["end_frame"]), "")
            label = f"P{name[-1]}   F{n:03d}   {n / FPS:.3f}s   {kind}"
            draw.text((x + 5, y + height + 3), label, font=font, fill="#ffbe66" if kind else "#e6ecf3")
    board.save(target)


def review_motion(pass2: Path, out_dir: Path, expected_frames: int, pass1: Path | None = None) -> dict:
    if not 1 <= expected_frames <= 3600:
        raise ValueError("Expected 1..3600 frames")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"pass1": pass1, "pass2": pass2}
    tracks = {k: _measure(p.resolve(strict=True), expected_frames, out_dir) for k, p in paths.items() if p}
    cues = [c for k, track in tracks.items() for c in _cues(k, track["per_frame"])]
    last = expected_frames - 1
    marks = {round(i * last / 7) for i in range(8)}
    # Bound sheet size on busy shots. All events are retained in JSON.
    for cue in cues[:4]:
        n = cue["frame"]
        marks.update((max(0, n - 1), n, min(last, max(n + 1, cue["end_frame"]))))
    sheet = out_dir / "motion-contact.png"
    _sheet(tracks, cues, sorted(marks), sheet)
    result = dict(
        fps=FPS, frames=expected_frames, sampled_frames=sorted(marks), contact_sheet=str(sheet),
        notes="Review cues only. Frame ranges are zero-based and inclusive. Cuts, focus pulls and still shots can trigger cues.",
        luma_grid=list(GRID), delta="Mean absolute change from previous frame (0..255)",
        detail="Mean absolute difference from 3x3 box blur (0..255)", cues=cues, tracks=tracks,
    )
    write_json(out_dir / "motion.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pass2", type=Path, required=True)
    parser.add_argument("--pass1", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    report = review_motion(args.pass2, args.out_dir, args.frames, args.pass1)
    print(json.dumps({"report": str(args.out_dir / "motion.json"), "cues": report["cues"]}, indent=2))


if __name__ == "__main__":
    main()
