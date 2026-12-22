"""CPU-only media QA, side-by-side packaging, 100% crop sheets, and blind ASR."""
from __future__ import annotations

import argparse
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import REPO_ROOT, load_config, resolve_binary, resolve_repo_path

CFG = load_config()
EXPORT = resolve_repo_path(CFG["exports_dir"])
EVIDENCE = resolve_repo_path(CFG["evidence_dir"])
FFMPEG = resolve_binary(CFG["ffmpeg"], "ffmpeg")
FFPROBE = resolve_binary(CFG["ffprobe"], "ffprobe")
FONT = Path(CFG["font"])
WHISPER = Path(CFG["whisper_script"])
SENSEVOICE = Path(CFG["sensevoice_dir"])

LEFT = "左：一采直出"
RIGHT = "右：3D 潜空间二采精修"
FPS = 24
FRAMES = 124
COMPARISON = "pass1-vs-pass2-side-by-side.mp4"
CROPS = "pass1-vs-pass2-100pct-crops.png"


def _load_font(size_px: int):
    if FONT.is_file():
        return ImageFont.truetype(str(FONT), size_px)
    return ImageFont.load_default()


def run(*args):
    result = subprocess.run(
        [str(arg) for arg in args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}\n{result.stderr.decode('utf-8', 'replace')[-5000:]}")
    return result


def ff(*args, level: str = "error"):
    return run(
        FFMPEG, "-hide_banner", "-v", level, "-xerror", "-nostdin", "-n",
        "-filter_threads", 2, "-filter_complex_threads", 2, *args,
    )


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def probe(path: Path) -> dict:
    return json.loads(
        run(FFPROBE, "-v", "error", "-show_streams", "-show_format", "-count_frames", "-of", "json", path).stdout
    )


def source_video(info: dict) -> dict:
    return next(stream for stream in info["streams"] if stream["codec_type"] == "video")


def size(info: dict) -> tuple[int, int]:
    video = source_video(info)
    return (int(video["width"]), int(video["height"]))


def clip_evidence(path: Path, tracks: int, expected_frames: int = FRAMES, expected_fps: int = FPS) -> dict:
    info = probe(path)
    video = source_video(info)
    audio = [stream for stream in info["streams"] if stream["codec_type"] == "audio"]
    if len(audio) != tracks or any(stream["channels"] != 2 for stream in audio):
        raise ValueError(f"Expected {tracks} stereo track(s): {path}")

    pts_info = json.loads(
        run(
            FFPROBE, "-v", "error", "-threads", 2, "-select_streams", "v:0",
            "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
            "-of", "json", path,
        ).stdout
    )
    pts = [float(frame["best_effort_timestamp_time"]) for frame in pts_info["frames"]]
    if (
        int(video["nb_read_frames"]) != expected_frames
        or len(pts) != expected_frames
        or Fraction(video["avg_frame_rate"]) != expected_fps
        or max(abs(pts[i] - pts[0] - i / expected_fps) for i in range(expected_frames)) > 0.00001
    ):
        raise ValueError(f"Expected {expected_frames} regularly timed frames at {expected_fps}fps: {path}")

    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    ff("-threads", 2, "-i", path, "-map", "0:v:0", "-map", "0:a", "-threads", 2, "-f", "null", null_sink)

    pcm_hashes = []
    audio_stats = []
    for i, stream in enumerate(audio):
        audio_map = f"0:a:{i}"
        pcm = ff("-i", path, "-map", audio_map, "-vn", "-c:a", "pcm_s16le", "-f", "s16le", "-").stdout
        if not pcm:
            raise ValueError(f"Audio track {i} decodes to zero bytes: {path}")
        pcm_hashes.append(hashlib.sha256(pcm).hexdigest())
        volume = ff(
            "-i", path, "-map", audio_map, "-vn", "-af", "volumedetect",
            "-f", "null", null_sink, level="info",
        ).stderr.decode("utf-8", "replace")
        levels = {
            key: float(number)
            for key, number in re.findall(r"(mean_volume|max_volume):\s*(-?[\d.]+)\s*dB", volume)
        }
        if not levels or levels["max_volume"] <= -90:
            raise ValueError(f"Audio track {i} is effectively silent: {path}")
        samples = len(pcm) // 4
        sample_rate = int(stream["sample_rate"])
        duration = samples / sample_rate
        start_offset = float(stream.get("start_time", 0)) - pts[0]
        audio_stats.append(
            dict(
                track_index=i,
                sample_rate_hz=sample_rate,
                pcm_samples_per_channel=samples,
                pcm_duration_s=duration,
                track_start_minus_video_start_s=start_offset,
                decoded_end_minus_video_end_s=start_offset + duration - expected_frames / expected_fps,
                **levels,
            )
        )
    return dict(
        path=str(path),
        sha256=file_hash(path),
        ffprobe=info,
        frames=expected_frames,
        fps=expected_fps,
        video_duration_s=expected_frames / expected_fps,
        frame_pts_s=pts,
        full_av_decode=True,
        decoded_stereo_pcm_sha256=pcm_hashes,
        audio_stats=audio_stats,
    )


def fit(canvas: tuple[int, int]) -> str:
    width, height = canvas
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=bicubic,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )


def frames_from(path: Path, selected: list[int], canvas: tuple[int, int] | None = None) -> dict[int, Image.Image]:
    frame_filter = f"select={' + '.join(f'eq(n\\,{i})' for i in selected)}"
    if canvas:
        frame_filter += f",{fit(canvas)}"
        width, height = canvas
    else:
        width, height = size(probe(path))
    raw = ff(
        "-threads", 2, "-i", path, "-map", "0:v:0", "-an", "-vf", frame_filter,
        "-fps_mode", "passthrough", "-threads", 1, "-c:v", "rawvideo", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-",
    ).stdout
    stride = width * height * 3
    if len(raw) != len(selected) * stride:
        raise ValueError(f"Selected frame extraction returned the wrong size: {path}")
    return {
        frame: Image.frombytes("RGB", (width, height), raw[i * stride:(i + 1) * stride])
        for i, frame in enumerate(selected)
    }


def inspect_pair(
    paths: tuple[Path, Path], directory: Path, save_contact: bool = True,
    expected_sizes: bool = False, expected_frames: int = FRAMES,
):
    if expected_frames < 1:
        raise ValueError("Expected a positive frame count")
    started = time.perf_counter()
    records = [clip_evidence(path, tracks=1, expected_frames=expected_frames) for path in paths]
    if expected_sizes and (
        size(records[0]["ffprobe"]) not in ((960, 544), (576, 1024))
        or size(records[1]["ffprobe"]) not in ((1440, 832), (1280, 736), (864, 1536))
    ):
        raise ValueError("Delivered clip sizes differ from standard H3 two-pass sizes")

    if save_contact:
        if expected_frames == FRAMES:
            marks = [0, 12, 19, 29, 42, 54, 66, 78, 90, 102, 112, 123]
        else:
            # Include both endpoints without requesting the same frame twice for short clips.
            count = min(12, expected_frames)
            marks = [round(i * (expected_frames - 1) / max(1, count - 1)) for i in range(count)]
        width, height = 360, 208
        header, row = 34, 232
        board = Image.new("RGB", (4 * width, header + ((len(marks) + 1) // 2) * row), "#131722")
        draw = ImageDraw.Draw(board)
        label_font = _load_font(16)
        for panel, path in enumerate(paths):
            contact_frames = frames_from(path, marks, (width, height))
            x_offset = panel * 2 * width
            draw.text((x_offset + 12, 8), (LEFT, RIGHT)[panel], font=label_font, fill="#F4F2E9")
            for i, frame in enumerate(marks):
                x, y = x_offset + i % 2 * width, header + i // 2 * row
                board.paste(contact_frames[frame], (x, y))
                draw.text((x + 8, y + height + 1), f"F{frame:03d}   {frame / FPS:.3f}s", font=label_font, fill="#E9EDF5")
        directory.mkdir(parents=True, exist_ok=True)
        board.save(directory / "ordered-frame-contact-sheet.png")

    technical = dict(
        recorded_at=datetime.now().astimezone().isoformat(),
        elapsed_s=time.perf_counter() - started,
        expected_clip_count=2,
        pass1=records[0],
        pass2=records[1],
    )
    write_json(directory / "technical-av-qa.json", technical)
    return records


def panel_source_ssim(
    source: Path, comparison: Path, panel: int, canvas: tuple[int, int], header: int,
    expected_frames: int = FRAMES,
) -> dict:
    width, height = canvas
    conversion = fit(canvas) if panel == 0 else "setsar=1"
    filters = (
        f"[0:v]{conversion},setpts=PTS-STARTPTS[s];"
        f"[1:v]crop={width}:{height}:{panel * width}:{header},setsar=1,setpts=PTS-STARTPTS[c];"
        "[s][c]ssim=stats_file=-:shortest=1[v]"
    )
    null_sink = "NUL" if os.name == "nt" else "/dev/null"
    results = ff(
        "-threads", 2, "-i", source, "-threads", 2, "-i", comparison,
        "-filter_complex", filters, "-map", "[v]", "-an", "-f", "null", null_sink,
    ).stdout
    scores = [float(value) for value in re.findall(r"All:([\d.]+)", results.decode("ascii"))]
    if len(scores) != expected_frames or min(scores) < 0.94:
        raise ValueError(f"Comparison panel {panel} did not preserve source frames")
    return dict(frames_checked=len(scores), minimum=min(scores), mean=sum(scores) / len(scores))


def validate_comparison(comparison: dict, sources: list[dict], expected_size: tuple[int, int]):
    if size(comparison["ffprobe"]) != expected_size:
        raise ValueError("Comparison is not exactly two equal-width panels and title bar")
    native = [source["decoded_stereo_pcm_sha256"][0] for source in reversed(sources)]
    if comparison["decoded_stereo_pcm_sha256"] != native:
        raise ValueError("Comparison audio differs from the respective native audio tracks")


def comparison_frames(records: list[dict]) -> int:
    frames = records[0]["frames"]
    if not isinstance(frames, int) or frames <= 0 or records[1]["frames"] != frames:
        raise ValueError("Both inspected passes must have the same positive frame count")
    return frames


def comparison_video(paths: tuple[Path, Path], records: list[dict], export_dir: Path, evidence_dir: Path) -> dict:
    expected_frames = comparison_frames(records)
    width, height = size(records[1]["ffprobe"])
    header = 64
    title_image = Image.new("RGB", (width * 2, header), "#10141e")
    labels = ImageDraw.Draw(title_image)
    typeface = _load_font(28)
    for panel, caption in enumerate((LEFT, RIGHT)):
        labels.text((panel * width + 32, 10), caption, font=typeface, fill="#F4F2E9")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    header_path = evidence_dir / "comparison-header.png"
    title_image.save(header_path)

    filters = (
        f"[0:v:0]{fit((width, height))},setpts=PTS-STARTPTS[l];"
        "[1:v:0]setsar=1,setpts=PTS-STARTPTS[r];"
        "[l][r]hstack=inputs=2:shortest=1[panels];"
        "[2:v:0]setsar=1[header];"
        "[header][panels]vstack=inputs=2:shortest=1[v]"
    )
    target = export_dir / COMPARISON
    if target.is_file():
        data = clip_evidence(target, tracks=2, expected_frames=expected_frames)
    else:
        temporary = export_dir / (target.stem + ".partial.mp4")
        if temporary.exists():
            raise FileExistsError(f"Previous comparison attempt left {temporary}")
        try:
            ff(
                "-threads", 2, "-i", paths[0], "-threads", 2, "-i", paths[1],
                "-loop", 1, "-framerate", FPS, "-i", header_path,
                "-filter_complex", filters,
                "-map", "[v]", "-map", "1:a:0", "-map", "0:a:0",
                "-c:v", "libx264", "-threads:v", 5, "-preset", "fast", "-crf", 16,
                "-pix_fmt", "yuv420p", "-c:a", "copy",
                "-disposition:a:0", "default", "-disposition:a:1", "0",
                "-metadata:s:a:0", "handler_name=Pass 2 native stereo",
                "-metadata:s:a:1", "handler_name=Pass 1 native stereo",
                "-movflags", "+faststart", temporary,
            )
            data = clip_evidence(temporary, tracks=2, expected_frames=expected_frames)
            validate_comparison(data, records, (width * 2, height + header))
            temporary.rename(target)
            data["path"] = str(target)
            data["ffprobe"]["format"]["filename"] = str(target)
        finally:
            temporary.unlink(missing_ok=True)

    validate_comparison(data, records, (width * 2, height + header))
    data["panel_source_ssim"] = [
        panel_source_ssim(source, target, panel, (width, height), header, expected_frames=expected_frames)
        for panel, source in enumerate(paths)
    ]
    data["captions"] = [LEFT, RIGHT]
    data["audio_track_order"] = ["pass2 (default)", "pass1 (selectable)"]
    data["left_fit"] = "Bicubic with aspect preserved and padding. The original pass 1 asset is unchanged."
    return data


def crop_sheet(paths: tuple[Path, Path], records: list[dict], roi_path: Path, export_dir: Path) -> dict:
    expected_frames = comparison_frames(records)
    canvas = size(records[1]["ffprobe"])
    regions = json.loads(roi_path.read_text(encoding="utf-8-sig"))
    if not regions:
        raise ValueError(f"Specify at least one crop in --regions {roi_path}")
    for region in regions:
        frame = region["frame"]
        if not isinstance(frame, int) or not 0 <= frame < expected_frames:
            raise ValueError(f"Crop frame {frame} outside 0..{expected_frames - 1}. Update --regions {roi_path}")
        boxes = [region["left"], region.get("right", region["left"])]
        if any(not (0 <= x < right <= canvas[0] and 0 <= y < bottom <= canvas[1]) for x, y, right, bottom in boxes):
            raise ValueError(f"Crop outside {canvas[0]}x{canvas[1]} canvas: {region}. Update --regions {roi_path}")
    marks = sorted({region["frame"] for region in regions})
    layers = [frames_from(path, marks, canvas if panel == 0 else None) for panel, path in enumerate(paths)]

    rows = []
    for region in regions:
        frame = region["frame"]
        boxes = [region["left"], region.get("right", region["left"])]
        tiles = [layer[frame].crop(tuple(box)) for layer, box in zip(layers, boxes)]
        if tiles[0].size != tiles[1].size:
            raise ValueError(f"Left/right areas must use the same pixel dimensions: {region}")
        rows.append((f"{region['label']}  ·  F{frame:03d}  {frame / FPS:.3f}s", tiles))

    column = max(440, max(tiles[0].width + 40 for _, tiles in rows))
    height = 56 + sum(46 + tiles[0].height for _, tiles in rows)
    chart = Image.new("RGB", (column * 2, height), "#171b24")
    draw = ImageDraw.Draw(chart)
    title_font = _load_font(21)
    row_font = _load_font(17)
    for panel, caption in enumerate((LEFT + "（等比对齐后取样）", RIGHT + "（原分辨率）")):
        draw.text((panel * column + 18, 14), caption, font=title_font, fill="#f4f2e9")

    y = 56
    for caption, tiles in rows:
        draw.text((18, y + 2), caption, font=row_font, fill="#e6e4dc")
        y += 30
        for panel, tile in enumerate(tiles):
            chart.paste(tile, (panel * column + 18, y))
        y += tiles[0].height + 16

    export_dir.mkdir(parents=True, exist_ok=True)
    target = export_dir / CROPS
    chart.save(target)
    return dict(
        path=str(target),
        sha256=file_hash(target),
        shared_canvas=list(canvas),
        scale_note="One common-canvas pixel per output PNG pixel, no crop enlargement.",
        regions=regions,
    )


def blind_asr(paths: tuple[Path, Path], evidence_dir: Path | None = None, first_number: int = 1, use_whisper: bool = True):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    evidence_dir = evidence_dir or EVIDENCE
    evidence_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(SENSEVOICE / "runtime"))
    import numpy as np
    import sherpa_onnx

    model = SENSEVOICE / "model.int8.onnx"
    tokens = SENSEVOICE / "tokens.txt"
    started = time.perf_counter()
    asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model), tokens=str(tokens), num_threads=2, use_itn=True, provider="cpu",
    )
    model_load_s = time.perf_counter() - started
    model_sha256 = file_hash(model)
    for number, clip in enumerate(paths, first_number):
        decoded = ff(
            "-threads", 2, "-i", clip, "-map", "0:a:0", "-vn", "-ac", 1,
            "-ar", 16000, "-c:a", "pcm_f32le", "-f", "f32le", "-",
        ).stdout
        samples = np.frombuffer(decoded, dtype="<f4").copy()
        stream = asr.create_stream()
        stream.accept_waveform(16000, samples)
        start = time.perf_counter()
        asr.decode_stream(stream)
        result = stream.result
        evidence = dict(
            model="SenseVoice-Small INT8 / sherpa-onnx",
            device="cpu",
            model_path=str(model),
            model_sha256=model_sha256,
            model_load_s=model_load_s,
            inference_s=time.perf_counter() - start,
            input_file=str(clip),
            input_sha256=file_hash(clip),
            decoded_16k_mono_pcm_sha256=hashlib.sha256(decoded).hexdigest(),
            language_hint_supplied=False,
            script_or_expected_text_supplied=False,
            raw_transcript=result.text,
            timestamps=list(result.timestamps),
            tokens=list(result.tokens),
        )
        write_json(evidence_dir / f"pass{number}-sensevoice-blind.json", evidence)
    del asr

    if not use_whisper:
        return
    for number, clip in enumerate(paths, first_number):
        run(sys.executable, "-B", WHISPER, "--input", clip, "--output", evidence_dir / f"pass{number}-whisper-blind.json")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inspect", "compare", "asr"))
    parser.add_argument("--pass1", type=Path, default=EXPORT / "pass1-turbo8-native-av.mp4")
    parser.add_argument("--pass2", type=Path, default=EXPORT / "pass2-latent-refine-native-av.mp4")
    parser.add_argument("--regions", type=Path, default=REPO_ROOT / "config" / "crop-regions.rainy-car.json")
    parser.add_argument("--export-dir", type=Path, default=EXPORT)
    parser.add_argument("--evidence-dir", type=Path, default=EVIDENCE)
    parser.add_argument("--frames", type=int, help=f"Expected frames in both clips for inspect (default {FRAMES})")
    args = parser.parse_args()
    if args.frames is not None and (args.mode != "inspect" or args.frames < 1):
        parser.error("--frames requires inspect mode and a positive frame count")

    paths = (args.pass1.resolve(strict=True), args.pass2.resolve(strict=True))
    args.evidence_dir.mkdir(exist_ok=True, parents=True)
    if args.mode == "asr":
        blind_asr(paths, evidence_dir=args.evidence_dir)
    elif args.mode == "inspect":
        inspect_pair(paths, args.evidence_dir, expected_frames=args.frames or FRAMES)
    else:
        started = time.perf_counter()
        report = json.loads((args.evidence_dir / "technical-av-qa.json").read_text(encoding="utf-8"))
        records = [report["pass1"], report["pass2"]]
        if [file_hash(path) for path in paths] != [record["sha256"] for record in records]:
            raise ValueError("Source clips changed after technical inspection")
        comparison = comparison_video(paths, records, args.export_dir, args.evidence_dir)
        crops = crop_sheet(paths, records, args.regions, args.export_dir)
        write_json(
            args.evidence_dir / "comparison-verification.json",
            dict(comparison=comparison, crops=crops, elapsed_s=time.perf_counter() - started),
        )


if __name__ == "__main__":
    main()
