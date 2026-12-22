"""Pack a fixed-scale sequence of 8-bit Z passes for H3 Fun ControlNet, on CPU."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

if __package__:
    from .composite_layers import ffmpeg_pipe, inspect_video
    from .h3_preflight import sha256
else:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from composite_layers import ffmpeg_pipe, inspect_video
    from h3_preflight import sha256


def numbered_frames(folder: Path, count: int, start: int = 0) -> list[Path]:
    if count < 5 or count > 3600 or (count - 5) % 17 or start < 0:
        raise ValueError("Expected 17k+5 frames in 5..3600 and a nonnegative start")
    files = {}
    for path in folder.iterdir():
        if path.suffix.lower() != ".png" or not path.stem.isdecimal():
            continue
        index = int(path.stem)
        if index in files:
            raise ValueError(f"Duplicate frame {index}: {files[index].name}, {path.name}")
        files[index] = path
    expected = set(range(start, start + count))
    if files.keys() != expected:
        raise ValueError(f"Missing {sorted(expected - files.keys())[:8]}, "
                         f"unexpected {sorted(files.keys() - expected)[:8]}")
    return [files[i] for i in range(start, start + count)]


def read_plane(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        if (image.format != "PNG" or image.mode != "L" or image.n_frames != 1
                or image.size != size or "transparency" in image.info):
            raise ValueError(f"{path.name}: expected one opaque 8-bit grayscale PNG of size {size}")
        return np.asarray(image)


def pack(folder: Path, output: Path, size: tuple[int, int], count: int, *,
         start: int = 0, background: Path | None = None, cutoff: int = 0) -> dict:
    """Write a clip and receipt to a new directory. Never normalize individual frames."""
    if len(size) != 2 or any(x <= 0 or x % 32 for x in size):
        raise ValueError("Width and height must be positive multiples of 32")
    if not 0 <= cutoff < 255 or (cutoff and background is None):
        raise ValueError("Use a background for a nonzero cutoff in 0..254")
    if output.exists():
        raise FileExistsError(output)
    paths = numbered_frames(folder, count, start)
    files = {p.name: sha256(p) for p in paths}
    background_hash = sha256(background) if background else None
    backdrop = read_plane(background, size) if background else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        pending = Path(work) / "packed"
        pending.mkdir()
        movie = pending / "depth.mp4"
        spans = []
        with ffmpeg_pipe(["-n", "-f", "rawvideo", "-pix_fmt", "gray",
                          "-s", f"{size[0]}x{size[1]}", "-framerate", 24, "-i", "pipe:0",
                          "-an", "-c:v", "libx264", "-crf", 5, "-preset", "fast",
                          "-threads", 3, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                          "-movie_timescale", 24000, movie],
                         encode=True) as stream:
            for path in paths:
                plane = read_plane(path, size)
                if backdrop is not None:
                    plane = np.where(plane <= cutoff, backdrop, plane)
                spans.append([int(plane.min()), int(plane.max())])
                stream.write(plane.tobytes())
        if not any(lo != hi for lo, hi in spans):
            raise ValueError("The entire sequence lacks spatial depth information")
        video = inspect_video(movie)
        if (video.frames, video.fps, video.size, video.audio) != (count, 24, size, False):
            raise RuntimeError("Control video did not retain the requested dimensions and timing")
        if any(sha256(p) != files[p.name] for p in paths) or (
                background and sha256(background) != background_hash):
            raise RuntimeError("Depth input changed while encoding")
        result = dict(frames=count, fps=24, width=size[0], height=size[1], start=start,
                      cutoff=cutoff, background_sha256=background_hash, inputs=files,
                      input_ranges=spans, sha256=sha256(movie))
        (pending / "control.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        pending.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Folder with numbered grayscale PNGs")
    parser.add_argument("--out-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--background", type=Path, help="Static depth PNG on the same scale")
    parser.add_argument("--cutoff", type=int, default=0, help="Use background where depth <= cutoff")
    args = parser.parse_args()
    result = pack(args.input, args.out_dir, (args.width, args.height), args.frames,
                  start=args.start, background=args.background, cutoff=args.cutoff)
    print(result["sha256"], args.out_dir / "depth.mp4")


if __name__ == "__main__":
    main()
