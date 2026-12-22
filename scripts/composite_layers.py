"""CPU-only, linear-light composition of frame-aligned SDR plates and masks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter

if __package__:
    from . import qa_preserved_audio as qa
else:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import qa_preserved_audio as qa


@dataclass(frozen=True)
class Video:
    size: tuple[int, int]
    frames: int
    fps: Fraction
    transfer: str
    range: str
    audio: bool


def inspect_video(path: Path, *, plate=False) -> Video:
    """Measure decoded timestamps rather than trusting the container's nominal fps."""
    streams = qa.probe(path, "-show_streams")["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    if len(videos) != 1:
        raise ValueError(f"Expected one video stream in {path}")
    if plate and audio and (len(audio) != 1 or audio[0]["codec_name"] != "aac"):
        raise ValueError("Base video must be silent or have one AAC track")
    s = videos[0]
    size = (s["width"], s["height"])
    if (s.get("sample_aspect_ratio", "1:1") not in ("1:1", "N/A", "0:1")
            or any(item.get("rotation", 0) for item in s.get("side_data_list", []))
            or s.get("field_order", "progressive") not in ("progressive", "unknown")):
        raise ValueError(f"Expected progressive, square pixels without rotation in {path}")
    if plate and (any(n % 2 for n in size) or s["pix_fmt"] not in ("yuv420p", "yuvj420p")):
        raise ValueError("Expected an even-sized 8-bit 4:2:0 SDR base")
    transfer = s.get("color_transfer", "bt709")
    value_range = s.get("color_range", "pc" if s["pix_fmt"].startswith("yuvj") else "tv")
    if (transfer not in ("bt709", "iec61966-2-1") or value_range not in ("pc", "tv")
            or s.get("color_space", "bt709") not in ("bt709", "gbr")
            or s.get("color_primaries", "bt709") != "bt709"):
        raise ValueError(f"Convert {path} to SDR BT.709 first")
    tick, fps = Fraction(s["time_base"]), Fraction(s["avg_frame_rate"])
    frames = qa.probe(path, "-select_streams", "v:0", "-show_frames",
                      "-show_entries", "frame=best_effort_timestamp,width,height").get("frames", [])
    pts = [f["best_effort_timestamp"] for f in frames]
    if (not pts or fps <= 0 or pts[0] != 0 or any(a >= b for a, b in zip(pts, pts[1:]))
            or any(abs(t * tick - i / fps) > tick / 2 for i, t in enumerate(pts))
            or any((f["width"], f["height"]) != size for f in frames)
            or ("nb_frames" in s and int(s["nb_frames"]) != len(pts))
            or ("duration_ts" in s and abs(s["duration_ts"] * tick - len(pts) / fps) > tick)):
        raise ValueError(f"Expected complete, fixed-size CFR video starting at PTS 0 in {path}")
    return Video(size, len(pts), fps, transfer, value_range, bool(audio))


@contextmanager
def ffmpeg_pipe(args, *, encode=False):
    # A file sink prevents stderr backpressure on long jobs. Never pipe audio via Python.
    with TemporaryFile() as errors:
        with subprocess.Popen(
            [str(qa.FFMPEG), "-nostdin", "-v", "error", "-xerror", "-filter_threads", "2",
             *map(str, args)], stderr=errors, stdin=subprocess.PIPE if encode else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL if encode else subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            stream = proc.stdin if encode else proc.stdout
            try:
                yield stream
                stream.close()
            except BrokenPipeError:
                pass
            except BaseException:
                proc.kill()
                raise
            code = proc.wait()
            if code or errors.tell():
                errors.seek(0)
                raise RuntimeError(f"ffmpeg ({code}): {errors.read(1600).decode('utf-8', 'replace')}")


@contextmanager
def decode(path, video, *, offset=0, count=None, gray=False):
    w, h = video.size
    count = video.frames - offset if count is None else count
    if offset + count > video.frames:
        raise ValueError(f"Too few video frames in {path}")
    vf = (f"trim=start_frame={offset}:end_frame={offset + count},"
          f"scale=in_color_matrix=bt709:in_range={video.range}:out_range=pc")
    args = ["-hwaccel", "none", "-threads", 2, "-i", path, "-map", "0:v:0", "-an",
            "-vf", vf, "-fps_mode", "passthrough", "-pix_fmt", "gray" if gray else "rgba",
            "-threads", 1, "-f", "rawvideo", "pipe:1"]
    with ffmpeg_pipe(args) as stream:
        shape = (h, w) if gray else (h, w, 4)
        length = math.prod(shape)

        def read_frame():
            data = stream.read(length)
            if len(data) != length:
                raise ValueError(f"Truncated frame in {path}")
            return np.frombuffer(data, dtype=np.uint8).reshape(shape)

        yield read_frame
        if stream.read(1):
            raise ValueError(f"Unexpected extra frames in {path}")


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def number(value, low, high, name):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return value


def read_rgba(path, size):
    with Image.open(path) as image:
        if image.size != size or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Expected one {size} image in {path}, got {image.size}")
        if image.mode.startswith("I;16"):
            image = Image.fromarray((np.asarray(image) / 257).round().astype(np.uint8))
        return np.asarray(image.convert("RGBA"))


def mask_plane(rgba, channel):
    if channel == "alpha":
        return rgba[:, :, 3]
    if channel == "luma":
        return np.asarray(Image.fromarray(rgba).convert("L"))
    raise ValueError("mask_channel must be luma or alpha")


def media(stack, path, video, offset, count):
    """Return a one-frame-at-a-time reader for stills, indexed sequences or video."""
    if path.is_dir():
        files = {}
        for f in path.iterdir():
            m = re.search(r"(\d+)\.(png|tiff?|bmp|jpe?g|webp)$", f.name, re.I)
            if m:
                index = int(m[1])
                if index in files:
                    raise ValueError(f"Ambiguous frame {index} in {path}, use an explicit pattern")
                files[index] = f
        first = min(files, default=0)
        paths = [files.get(i) for i in range(first + offset, first + offset + count)]
    elif pattern := re.search(r"%0?([1-9]\d?)?d|#+", path.name):
        pad = len(pattern[0]) if pattern[0].startswith("#") else int(pattern[1] or 0)
        paths = [path.with_name(path.name.replace(pattern[0], str(i).zfill(pad)))
                 for i in range(offset, offset + count)]
    elif path.suffix.lower() in (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".webp"):
        if offset:
            raise ValueError(f"A still image has no offset: {path}")
        still = read_rgba(path, video.size)
        return lambda: still
    else:
        clip = inspect_video(path.resolve(strict=True))
        if clip.size != video.size or clip.fps != video.fps:
            raise ValueError(f"Overlay or mask size/fps mismatch in {path}")
        read = stack.enter_context(decode(path, clip, offset=offset, count=count))
        read.transfer = clip.transfer
        return read
    for i, p in enumerate(paths):
        if p is None or not p.is_file():
            raise ValueError(f"Missing sequence frame at offset {offset+i} in {path}")
    iterator = iter(paths)
    return lambda: read_rgba(next(iterator), video.size)


def transfer_tables(trc):
    """Use the SDR transfer of each input and the plate's transfer for export."""
    x = np.arange(256, dtype=np.float32) / 255
    y = np.arange(65536, dtype=np.float32) / 65535
    if trc == "iec61966-2-1":
        linear = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
        coded = np.where(y <= .0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - .055)
    else:
        linear = np.where(x < .081, x / 4.5, ((x + .099) / 1.099) ** (1 / .45))
        coded = np.where(y < .018, y * 4.5, 1.099 * y ** .45 - .099)
    return linear, (coded * 255).round().astype(np.uint8)


DEFAULTS = {"overlay": "#ffffff", "mist": "#ffffff", "shadow": "#000000",
            "glow": "#47baff", "holdout": "#ffffff"}


def motion(layer, start, stop):
    def point(item):
        xy = item.get("offset", layer.get("offset", [0, 0]))
        if not isinstance(xy, list) or len(xy) != 2 or any(type(x) is not int for x in xy):
            raise ValueError("offset must be a pair of integer pixel offsets")
        opacity = number(item.get("opacity", layer.get("opacity", 1)), 0, 1, "opacity")
        return opacity, *xy

    keys = layer.get("keyframes", [])
    if not isinstance(keys, list):
        raise ValueError("keyframes must be a list")
    frames, points = [start], [point(layer)]
    for i, item in enumerate(keys):
        if not isinstance(item, dict) or set(item) - {"frame", "opacity", "offset"}:
            raise ValueError("Keyframes accept frame, opacity, offset")
        idx = integer(item.get("frame"), "keyframe.frame")
        if idx < start or idx >= stop or (i and idx <= frames[-1]):
            raise ValueError("Keyframes must increase within the layer")
        if idx == start:
            points[0] = point(item)
        else:
            frames.append(idx)
            points.append(point(item))
    return np.stack([np.interp(np.arange(start, stop), frames, axis)
                     for axis in zip(*points)], axis=1)


def make_match(layer, start, stop):
    """Small scene-wide adjustments in the same space as all foreground blends."""
    if set(layer) - {"type", "gain", "lift", "start_frame", "end_frame", "opacity", "keyframes"}:
        raise ValueError("match accepts gain, lift, frame interval, opacity and keyframes")
    settings = motion(layer, start, stop)
    if any("offset" in key for key in layer.get("keyframes", [])):
        raise ValueError("match does not translate the frame")

    def channels(name, default, low, high):
        values = layer.get(name, [default] * 3)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"{name} must contain three RGB numbers")
        return np.asarray([number(v, low, high, name) for v in values], dtype=np.float32)

    gain = channels("gain", 1, .5, 2)
    lift = channels("lift", 0, -.25, .25)

    def apply(index, canvas, original):
        if start <= index < stop:
            alpha = float(settings[index - start, 0])
            result = canvas * gain + lift
            np.clip(result, 0, 1, out=result)
            canvas += (result - canvas) * alpha
    return apply


def make_repair(stack, layer, root, video, start, stop):
    if __package__:
        from .mask_repair import SmallRepair
        from .mask_track import opencv
    else:
        from mask_repair import SmallRepair
        from mask_track import opencv
    fields = {"type", "mask", "mask_channel", "mask_offset", "start_frame", "end_frame",
              "radius_px", "feather_px", "max_area_ratio", "temporal", "opacity", "keyframes"}
    if "mask" not in layer or set(layer) - fields:
        raise ValueError("inpaint requires a small mask, no source, inversion, tint or offset")
    settings = motion(layer, start, stop)
    if any("offset" in key for key in layer.get("keyframes", [])):
        raise ValueError("inpaint cannot translate the mask")
    radius = integer(layer.get("radius_px", 3), "radius_px")
    feather = integer(layer.get("feather_px", 1), "feather_px")
    if not 1 <= radius <= 12 or feather > 6:
        raise ValueError("inpaint radius 1..12 px, feather 0..6 px")
    area = number(layer.get("max_area_ratio", .025), .000001, .05, "max_area_ratio")
    temporal = number(layer.get("temporal", .25), 0, .5, "temporal")
    offset = integer(layer.get("mask_offset", 0), "mask_offset")
    read = media(stack, root / layer["mask"], video, offset, stop - start)
    repair = SmallRepair(opencv(), *transfer_tables(video.transfer), radius, feather, area, temporal)

    def apply(index, canvas, original):
        if start <= index < stop:
            mask = mask_plane(read(), layer.get("mask_channel", "luma"))
            repair.apply(index, canvas, mask, settings[index-start, 0])

    apply.repair_stats = repair.stats
    return apply


def make_layer(stack, layer, root, video):
    fields = {"type", "source", "mask", "start_frame", "end_frame", "opacity", "feather_px",
              "offset", "color", "mask_channel", "invert_mask", "keyframes", "source_offset", "mask_offset"}
    if not isinstance(layer, dict):
        raise ValueError(f"Invalid layer or unknown keys: {layer!r}")
    kind = layer.get("type", "overlay")
    start = integer(layer.get("start_frame", 0), "start_frame")
    stop = integer(layer.get("end_frame", video.frames), "end_frame")
    if not start < stop <= video.frames:
        raise ValueError("Layer interval must be nonempty and within the plate")
    if kind == "match":
        return make_match(layer, start, stop)
    if kind == "inpaint":
        return make_repair(stack, layer, root, video, start, stop)
    if kind not in DEFAULTS or set(layer) - fields:
        raise ValueError(f"Invalid layer type or unknown keys: {layer!r}")
    if "source" in layer and kind not in ("overlay", "mist"):
        raise ValueError(f"{kind} takes a mask only")
    if "mask" not in layer and ("source" not in layer or any(
            name in layer for name in ("mask_offset", "mask_channel", "invert_mask"))):
        raise ValueError("Layer requires a mask")
    if "source" not in layer and "source_offset" in layer:
        raise ValueError("source_offset requires a source")
    if kind == "holdout" and "color" in layer:
        raise ValueError("holdout restores the original plate and cannot be tinted")
    settings = motion(layer, start, stop)
    color = layer.get("color", DEFAULTS[kind])
    feather = number(layer.get("feather_px", 0), 0, 512, "feather_px")
    channel = layer.get("mask_channel", "luma")
    invert = layer.get("invert_mask", False)
    if type(invert) is not bool or not isinstance(color, str) or not re.fullmatch("#[a-fA-F0-9]{6}", color):
        raise ValueError("Use boolean invert_mask and #RRGGBB color")
    srgb, _ = transfer_tables("iec61966-2-1")
    tint = srgb[list(bytes.fromhex(color[1:]))]
    readers = {}
    for key in ("mask", "source"):
        if key in layer:
            offset = integer(layer.get(key + "_offset", 0), key + "_offset")
            path = root / layer[key]
            readers[key] = media(stack, path, video, offset, stop - start)
    source_lut, _ = transfer_tables(getattr(readers.get("source"), "transfer", "iec61966-2-1"))

    def apply(index, canvas, original):
        if not start <= index < stop:
            return
        opacity, dx, dy = settings[index - start]
        x, y = round(dx), round(dy)
        w, h = video.size
        source = readers["source"]() if "source" in readers else None
        mask = mask_plane(readers["mask"](), channel) if "mask" in readers else None
        if opacity == 0 or abs(x) >= w or abs(y) >= h:
            return
        dst = np.s_[max(0, y):min(h, h+y), max(0, x):min(w, w+x)]
        src = np.s_[max(0, -y):min(h, h-y), max(0, -x):min(w, w-x)]
        if mask is not None and invert:
            mask = 255 - mask
        if source is not None:
            intrinsic = source[:, :, 3]
            mask = intrinsic if mask is None else ((mask.astype(np.uint16) * intrinsic + 127) // 255).astype(np.uint8)
        if feather:
            mask = np.asarray(Image.fromarray(mask).filter(ImageFilter.GaussianBlur(feather)))
        alpha = mask[src][..., None].astype(np.float32) * (float(opacity) / 255)
        under = canvas[dst]
        over = source_lut[source[src][:, :, :3]] * tint if source is not None else tint
        if kind in ("glow", "mist"):
            under += (1 - under) * over * alpha
        elif kind == "shadow":
            under *= 1 - (1 - over) * alpha
        else:
            if kind == "holdout":
                over = original[dst]
            under += (over - under) * alpha
    return apply


def render(plate, video, layers, root, destination, crf):
    linear, coded = transfer_tables(video.transfer)
    w, h = video.size
    args = ["-f", "rawvideo", "-video_size", f"{w}x{h}", "-pixel_format", "rgb24",
            "-framerate", video.fps, "-i", "pipe:0", "-i", plate, "-map", "0:v", "-map", "1:a:0?",
            "-vf", f"scale=in_range=pc:out_range={video.range}:out_color_matrix=bt709,format=yuv420p,"
                   f"setparams=range={video.range}:color_primaries=bt709:color_trc={video.transfer}:colorspace=bt709",
            "-c:v", "libx264", "-threads", 4, "-crf", crf, "-color_range", video.range,
            "-color_primaries", "bt709", "-colorspace", "bt709", "-color_trc", video.transfer,
            "-c:a", "copy", "-movflags", "+faststart", "-n", destination]
    with ExitStack() as stack:
        effects = [make_layer(stack, item, root, video) for item in layers]
        read = stack.enter_context(decode(plate, video))
        output = stack.enter_context(ffmpeg_pipe(args, encode=True))
        for i in range(video.frames):
            original = linear[read()[:, :, :3]]
            canvas = original.copy()
            for apply in effects:
                apply(i, canvas, original)
            values = np.rint(canvas.clip(0, 1, out=canvas) * 65535).astype(np.uint16)
            output.write(coded[values].tobytes())
    return [dict(layer_index=i, **effect.repair_stats) for i, effect in enumerate(effects)
            if hasattr(effect, "repair_stats")]


def composite(plate: Path, spec: Path, output: Path, report: Path | None = None, crf=15):
    report = report or output.with_suffix(".layers.json")
    if output.suffix.lower() != ".mp4" or report.suffix.lower() != ".json":
        raise ValueError("Use separate MP4 output and JSON report paths")
    for path in (output, report):
        if os.path.lexists(path):
            raise FileExistsError(f"Refusing to overwrite {path}")
    integer(crf, "crf")
    if crf > 51:
        raise ValueError("Invalid CRF")
    config = json.loads(spec.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or set(config) != {"layers"} or not isinstance(config["layers"], list) or not config["layers"]:
        raise ValueError("Expected a nonempty layers array")
    video = inspect_video(plate.resolve(strict=True), plate=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, TemporaryDirectory(dir=report.parent) as tmp2:
        candidate, evidence = Path(tmp) / "composite.mp4", Path(tmp2) / "report.json"
        repairs = render(plate, video, config["layers"], spec.parent, candidate, crf)
        after = inspect_video(candidate, plate=True)
        if after != video:
            raise ValueError(f"Frame count, size, fps, audio or color changed: {video} -> {after}")
        w, h = video.size
        data = dict(source=str(plate.resolve()), output=str(output.resolve()), errors=[],
                    checks={"video.cfr_bounds_and_count": True, "video.size_preserved": True,
                            "video.color_and_range_preserved": True, "video.full_decode": True},
                    size=[w, h], frames=video.frames, fps=str(video.fps), seconds=float(video.frames/video.fps),
                    color={"matrix": "bt709", "transfer": video.transfer, "range": video.range},
                    crf=crf, layers=config["layers"], repairs=repairs,
                    source_spec=str(spec.resolve()), audio_present=video.audio)
        if video.audio:
            qa.verify(SimpleNamespace(source=plate, output=candidate, expected_width=w, expected_height=h,
                                      expected_fps=video.fps, expected_frames=video.frames), data)
            if data["errors"]:
                raise ValueError("; ".join(data["errors"]))
        else:
            qa.run(qa.FFMPEG, "-nostdin", "-v", "error", "-xerror", "-threads", 2,
                   "-i", candidate, "-map", "0:v:0", "-f", "null", "-")
        data["technical_ok"] = True
        evidence.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Hard links publish complete files, never clobber a concurrent creator.
        os.link(evidence, report)
        try:
            os.link(candidate, output)
        except BaseException:
            if report.exists() and report.samefile(evidence):
                report.unlink()
            raise
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "layers", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--crf", type=int, default=15)
    args = parser.parse_args()
    try:
        data = composite(args.input, args.layers, args.output, args.report, args.crf)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, ZeroDivisionError) as exc:
        parser.error(str(exc))
    print(f"Verified {data['frames']} frames at {data['fps']} fps: {args.output}")


if __name__ == "__main__":
    main()
