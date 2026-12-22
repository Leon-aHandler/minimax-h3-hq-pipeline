"""Verify a CFR master with the original first AAC track, including encoder delay and padding."""
from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import zip_longest
import json
from pathlib import Path
import re
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_binary

CFG = load_config()
FFMPEG = resolve_binary(CFG["ffmpeg"], "ffmpeg")
FFPROBE = resolve_binary(CFG["ffprobe"], "ffprobe")


def run(*args) -> bytes:
    proc = subprocess.run(
        [str(a) for a in args], capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    # ffprobe can return status 0 despite emitting decoder errors at log level error.
    if proc.returncode or proc.stderr.strip():
        message = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"{Path(args[0]).name} (exit {proc.returncode}): {message[:1600]}")
    return proc.stdout


def probe(path: Path, *options) -> dict:
    return json.loads(run(FFPROBE, "-v", "error", "-threads", 2, *options, "-of", "json", path))


def audio_hash(path: Path, codec: str) -> str:
    digest = run(FFMPEG, "-nostdin", "-v", "error", "-xerror", "-threads", 2, "-i", path,
                 "-map", "0:a:0", "-c:a", codec, "-f", "hash", "-hash", "sha256", "pipe:1")
    match = re.fullmatch(rb"SHA256=([0-9a-f]{64})", digest.strip())
    if match is None:
        raise ValueError(f"Missing {codec} digest for {path}")
    return match[1].decode("ascii")


def audio_evidence(path: Path) -> tuple[dict, list[dict]]:
    data = probe(path, "-select_streams", "a:0", "-show_data_hash", "sha256", "-show_packets",
                 "-show_entries", "stream=codec_name,sample_rate,channels,channel_layout,time_base,"
                 "start_pts,duration_ts,initial_padding,extradata_hash:packet=pts,dts,duration,size,data_hash,side_data_list")
    packets = data.get("packets", [])
    if not packets or not data.get("streams"):
        raise ValueError(f"No audio packets in {path}")
    stream = data["streams"][0]
    if stream["codec_name"] != "aac":
        raise ValueError(f"Expected AAC, found {stream['codec_name']} in {path}")
    for index, packet in enumerate(packets):
        if not re.fullmatch(r"SHA256:[0-9a-f]{64}", packet.get("data_hash", "")):
            raise ValueError(f"Missing packet hash in {path} at index {index}")
        if not {"pts", "dts", "duration", "size"} <= packet.keys():
            raise ValueError(f"Incomplete audio packet metadata in {path} at index {index}")
    tick = Fraction(stream["time_base"])
    return {
        **stream, "packet_count": len(packets),
        "start_s": float(stream["start_pts"] * tick), "duration_s": float(stream["duration_ts"] * tick),
        "first_packet": packets[0], "last_packet": packets[-1],
        "first_packet_pts_s": float(packets[0]["pts"] * tick),
        "last_packet_pts_s": float(packets[-1]["pts"] * tick),
        "aac_payload_sha256": audio_hash(path, "copy"),
        "pcm_s16le_sha256": audio_hash(path, "pcm_s16le"),
    }, packets


def verify(args, report: dict) -> None:
    errors = report["errors"]
    checks = report["checks"]

    def same(label, expected, actual):
        checks[label] = expected == actual
        if expected != actual:
            errors.append(f"{label}: expected {expected!r}, got {actual!r}")

    src, before = audio_evidence(args.source)
    report["source_audio"] = src
    dst, after = audio_evidence(args.output)
    report["output_audio"] = dst
    for key in ("codec_name", "channels", "sample_rate", "channel_layout", "time_base", "start_pts",
                "duration_ts", "initial_padding", "extradata_hash", "packet_count", "first_packet_pts_s",
                "last_packet_pts_s", "aac_payload_sha256", "pcm_s16le_sha256"):
        same(f"audio.{key}", src.get(key), dst.get(key))

    # Compare every packet in order. Keep the report compact even for long programs.
    for label, fields in (("payload", ("size", "data_hash")),
                          ("timing", ("pts", "dts", "duration", "side_data_list"))):
        mismatches = 0
        for index, (a, b) in enumerate(zip_longest(before, after, fillvalue={})):
            changed = [key for key in fields if a.get(key) != b.get(key)]
            if changed:
                if not mismatches:
                    errors.append(f"First AAC {label} mismatch at packet index {index}: {', '.join(changed)}")
                mismatches += 1
        report[f"packet_{label}_mismatches"] = mismatches
        checks[f"audio.all_packets_{label}"] = mismatches == 0

    streams = probe(args.output, "-show_entries",
                    "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,time_base,start_pts,duration_ts")["streams"]
    same("output.audio_tracks", 1, sum(s["codec_type"] == "audio" for s in streams))
    videos = [s for s in streams if s["codec_type"] == "video"]
    same("output.video_tracks", 1, len(videos))
    if not videos:
        return
    video = report["video"] = videos[0]
    same("video.width", args.expected_width, video["width"])
    same("video.height", args.expected_height, video["height"])
    same("video.fps", str(args.expected_fps), str(Fraction(video["avg_frame_rate"])))
    # Decode with fail-fast error handling, then inspect every decoded presentation timestamp.
    run(FFMPEG, "-nostdin", "-v", "error", "-xerror", "-threads", 2, "-i", args.output,
        "-map", "0:v:0", "-an", "-f", "null", "-")
    frames = probe(args.output, "-select_streams", "v:0", "-show_frames",
                   "-show_entries", "frame=best_effort_timestamp,width,height").get("frames", [])
    video["decoded_frames"] = len(frames)
    same("video.decoded_frames", args.expected_frames, len(frames))
    if not frames:
        return
    checks["video.full_decode"] = True
    sizes = sorted({(f["width"], f["height"]) for f in frames})
    same("video.decoded_sizes", [(args.expected_width, args.expected_height)], sizes)
    tick = Fraction(video["time_base"])
    pts = [f["best_effort_timestamp"] for f in frames]
    step = 1 / args.expected_fps
    deviations = [abs((t - pts[0]) * tick - i * step) for i, t in enumerate(pts)]
    video.update(first_pts_s=float(pts[0] * tick), last_pts_s=float(pts[-1] * tick),
                 duration_s=float(video["duration_ts"] * tick), max_pts_deviation_s=float(max(deviations)))
    same("video.increasing_pts", True, all(b > a for a, b in zip(pts, pts[1:])))
    same("video.cfr_within_half_tick", True, max(deviations) <= tick / 2)
    same("video.duration_within_one_tick", True, abs(video["duration_ts"] * tick - len(pts) * step) <= tick)
    # Compare actual presentation bounds, excluding AAC priming and discard padding.
    audio_tick = Fraction(dst["time_base"])
    delta = dst["start_pts"] * audio_tick - pts[0] * tick
    tail = delta + dst["duration_ts"] * audio_tick - video["duration_ts"] * tick
    report.update(audio_minus_video_start_s=float(delta), audio_minus_video_end_s=float(tail))
    same("av.start_within_one_frame", True, abs(delta) <= step)
    same("av.end_within_one_frame", True, abs(tail) <= step)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--expected-fps", "--fps", type=Fraction, default=Fraction(24))
    parser.add_argument("--expected-width", "--width", type=int, default=1440)
    parser.add_argument("--expected-height", "--height", type=int, default=832)
    args = parser.parse_args()
    if min(args.expected_frames, args.expected_width, args.expected_height, args.expected_fps) <= 0:
        parser.error("Expected frame count, dimensions and frame rate must be positive")
    if args.report.suffix.lower() != ".json" or args.report.resolve() in {args.source.resolve(), args.output.resolve()}:
        parser.error("--report must be a separate JSON file")
    report = {"source": str(args.source.resolve()), "output": str(args.output.resolve()),
              "expected": {"frames": args.expected_frames, "fps": str(args.expected_fps),
                           "width": args.expected_width, "height": args.expected_height},
              "errors": [], "checks": {}}
    try:
        verify(args, report)
    except (OSError, RuntimeError, ValueError, KeyError, ZeroDivisionError) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    report["technical_ok"] = not report["errors"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["errors"]:
        print("\n".join(report["errors"]), file=sys.stderr)
        print(f"FAIL {args.report}", file=sys.stderr)
        return 1
    print(f"PASS {args.expected_frames} frames, {report['output_audio']['packet_count']} unchanged AAC packets, "
          f"matching PCM. Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
