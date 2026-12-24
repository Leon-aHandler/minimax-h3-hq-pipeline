"""Read-only independent checks of one or more local 24 fps mixed-film deliveries.

Run with the project's Python and -B. Only the explicitly named new JSON report
is written. No post-processing, rendering or NLE clients are invoked.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit
from urllib.request import url2pathname
import wave
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from config_loader import load_config, resolve_binary


STEMS = ("A1_dialogue", "A2_sfx", "A3_roomtone", "A4_music")
FORMATS = ("fcpxml", "otio", "edl", "jianying", "resolve_pack")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local(base, ref):
    if not ref:
        raise ValueError("Empty media reference")
    if str(ref).lower().startswith("file:"):
        uri = urlsplit(ref)
        if uri.netloc not in ("", "localhost"):
            raise ValueError(f"Non-local URI {ref}")
        ref = url2pathname(uri.path)
    if str(ref).replace("\\", "/").startswith("//") or "://" in str(ref):
        raise ValueError(f"Non-local reference {ref}")
    return (base / ref).resolve(strict=True)


def run(binary, *args):
    result = subprocess.run([binary, "-v", "error", "-protocol_whitelist", "file,pipe", *args],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode or result.stderr.strip():
        raise ValueError(f"{binary.name} returned {result.returncode}: {result.stderr[-800:]}")
    return result.stdout


def clock_s(stamp):
    hours, minutes, seconds = stamp.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def references(node):
    if isinstance(node, list):
        for child in node:
            yield from references(child)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key == "target_url":
                yield value
            else:
                yield from references(value)


class Audit:
    def __init__(self, ir_path, config, allow_single):
        self.base = ir_path.parent
        self.ir = read(ir_path)
        self.out = self.ir["outputs"]
        self.frames = self.ir["total_frames"]
        self.duration = self.frames / 24
        self.ff = resolve_binary(config["ffmpeg"], "ffmpeg")
        self.probe = resolve_binary(config["ffprobe"], "ffprobe")
        self.errors = []
        self.data = {"edit_ir": str(ir_path), "total_frames": self.frames,
                     "duration_s": self.duration, "errors": self.errors}
        self.media = []
        self.allow_single = allow_single

    def check(self, ok, message):
        if not ok:
            self.errors.append(message)

    def output(self, key):
        return local(self.base, self.out[key])

    def movie(self, key):
        path = self.output(key)
        info = json.loads(run(self.probe, "-count_frames", "-show_streams", "-show_format",
                              "-of", "json", path))
        video, = (s for s in info["streams"] if s["codec_type"] == "video")
        audio, = (s for s in info["streams"] if s["codec_type"] == "audio")
        tags = [video[k] for k in ("color_space", "color_primaries", "color_transfer", "color_range")]
        size = [video["width"], video["height"]]
        frames = int(video["nb_read_frames"])
        lengths = [float(s["duration"]) for s in (video, audio, info["format"])]
        self.check(size == [self.ir["width"], self.ir["height"]], f"{key}: dimensions {size}")
        self.check(frames == self.frames, f"{key}: decoded {frames} frames")
        self.check(all(Fraction(video[k]) == 24 for k in ("avg_frame_rate", "r_frame_rate")),
                   f"{key}: incorrect frame rate")
        self.check(tags == ["bt709", "bt709", "bt709", "tv"], f"{key}: unexpected color tags {tags}")
        self.check(all(abs(d - self.duration) <= .002 for d in lengths), f"{key}: durations {lengths}")
        self.check(all(abs(float(s["start_time"])) <= .002 for s in (video, audio)), f"{key}: A/V start")
        self.check(int(audio["sample_rate"]) == 48000 and audio["channels"] == 2,
                   f"{key}: expected 48 kHz stereo")
        # Force full video and audio decode and compare the decoded soundtrack across versions.
        pcm = run(self.ff, "-nostdin", "-xerror", "-threads", "2", "-i", path,
                  "-map", "0:v:0", "-f", "null", "-", "-map", "0:a:0",
                  "-c:a", "pcm_s32le", "-f", "hash", "-hash", "sha256", "-").strip()
        self.check(re.fullmatch(r"SHA256=[a-f0-9]{64}", pcm), f"{key}: invalid PCM hash")
        return {"path": str(path), "sha256": digest(path), "decoded_frames": frames,
                "fps": video["avg_frame_rate"], "size": size, "colors": tags,
                "duration_s": lengths, "sample_rate": int(audio["sample_rate"]),
                "channels": audio["channels"], "pcm_hash": pcm}

    def stems(self):
        result = {}
        for key in STEMS:
            path = local(self.base, self.out["stems"][key])
            with wave.open(str(path), "rb") as f:
                self.check(f.getnchannels() == 2 and f.getframerate() == 48000,
                           f"{key}: WAV format is not 48 kHz stereo")
                size = f.getsampwidth() * f.getnchannels()
                read_bytes = sum(len(chunk) for chunk in iter(lambda: f.readframes(65536), b""))
                count = read_bytes // size
                self.check(read_bytes == f.getnframes() * size == self.frames * 2000 * size,
                           f"{key}: expected {self.frames * 2000} samples, read {count}")
                result[key] = {"samples": count, "channels": f.getnchannels(), "rate": f.getframerate(),
                               "bit_depth": f.getsampwidth() * 8, "sha256": digest(path)}
        return result

    def sources(self):
        cursor, pins, engines = 0, {}, set()
        for clip in self.ir["clips"]:
            sid = clip["id"]
            self.check(clip["timeline_in_frames"] == cursor and clip["timeline_duration_frames"] > 0,
                       f"{sid}: gap or overlap in flattened timeline")
            cursor += clip["timeline_duration_frames"]
            src = local(self.base, clip["source_path"])
            media = local(self.base, clip["conformed_path"]) if clip.get("conformed_path") else src
            self.check(src.is_file() and media.is_file() and media.stat().st_size, f"{sid}: bad edit source")
            self.media.append(media)
            if sid in ("TITLE_CARD", "END_CARD") and not clip.get("origin"):
                continue
            origin = clip["origin"]
            engines.add(origin.get("video_override", origin)["engine"])
            for item in (origin, origin.get("video_override")):
                if not item:
                    continue
                path = local(self.base, item["path"])
                if path not in pins:
                    pins[path] = digest(path)
                self.check(pins[path] == item["sha256"], f"{sid}: changed original {path}")
                if item.get("receipt"):
                    receipt = read(local(self.base, item["receipt"]))
                    take = item.get("selected_take")
                    # The active take may have changed after export. Check the pinned version.
                    if take is not None and receipt.get("takes"):
                        receipt = next(r for r in receipt["takes"] if r["take_number"] == take)
                    self.check(receipt["sha256"] == pins[path], f"{sid}: receipt mismatch")
        self.check(cursor == self.frames, "Timeline length differs from total_frames")
        self.check(engines and engines <= {"h3", "flow"}, f"Unknown picture engine(s): {engines}")
        if not self.allow_single:
            self.check(engines == {"h3", "flow"} and len(set(pins.values())) >= 2,
                       "Expected both H3 and Flow picture sources with distinct originals")
        for event in self.ir.get("audio_events", []):
            local(self.base, event["path"])
        return {"engines": sorted(engines), "sha256": {str(p): h for p, h in pins.items()},
                "edit_media": [str(p) for p in self.media]}

    def subtitles(self):
        cues = self.ir["subtitles"]
        srt = self.output("srt_path").read_text(encoding="utf-8-sig").strip()
        blocks = re.split(r"\n\s*\n", srt) if srt else []
        self.check(len(cues) == len(blocks), "SRT count differs from edit IR")
        last = 0
        for i, cue in enumerate(cues):
            a, b = cue["start_s"], cue["end_s"]
            self.check(last <= a < b <= self.duration + .0001 and cue["text"].strip(),
                       f"Invalid or overlapping subtitle {i + 1}")
            last = b
            if i < len(blocks):
                _, stamps, text = blocks[i].split("\n", 2)
                x, y = map(clock_s, stamps.split(" --> "))
                self.check(abs(x-a) <= .001 and abs(y-b) <= .001 and text.strip() == cue["text"].strip(),
                           f"SRT #{i + 1} differs from IR")
        ass = self.output("ass_path").read_text(encoding="utf-8-sig")
        events = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
        for event in events:
            _, start, end, _ = event.split(",", 3)
            self.check(0 <= clock_s(start) < clock_s(end) <= self.duration + .01,
                       f"ASS outside timeline: {start}-{end}")
        self.check(not cues or events, "ASS has no visible events")
        return {"cues": len(cues), "srt": len(blocks), "ass_events": len(events)}

    def nle(self):
        nle = read(self.base / "nle_validation.json")
        report = nle["validation"]
        self.check(report["ok"] and not report["errors"], "NLE validation failed")
        paths = {}
        for kind in FORMATS:
            self.check(report["formats"][kind]["ok"], f"{kind}: failed validation")
            paths[kind] = local(self.base, nle["exported"][kind])
        root = ET.parse(paths["fcpxml"]).getroot()
        assets = {node.attrib["id"]: node.find("media-rep").attrib["src"]
                  for node in root.findall("./resources/asset")}
        spine = [assets[c.attrib["ref"]] for c in root.findall(".//spine/asset-clip")]
        jy = read(paths["jianying"])
        self.check(abs(jy["duration"]/1e6-self.duration) < .001 and jy["fps"] == 24, "Draft timing")
        edl = paths["edl"].read_text(encoding="utf-8-sig")
        refs = {"fcpxml": list(assets.values()),
                "otio": list(references(read(paths["otio"]))),
                "edl": re.findall(r"^\* SOURCE FILE: (.+)$", edl, re.MULTILINE),
                "jianying": [m["path"] for k in ("videos", "audios") for m in jy["materials"][k]]}
        self.check([local(paths["fcpxml"].parent, p) for p in spine] == self.media, "FCPXML picture order")
        for kind, values in refs.items():
            resolved = [local(paths[kind].parent, v) for v in values]
            self.check(all(p.is_file() for p in resolved) and set(self.media) <= set(resolved),
                       f"{kind}: missing or incorrect edit media")
            if kind == "edl":
                self.check(resolved == self.media, "EDL picture order")
        pack = paths["resolve_pack"]
        self.check((pack / "IMPORT_GUIDE.md").is_file(), "Missing Resolve guide")
        for key in ("fcpxml", "otio", "edl"):
            self.check(digest(pack / paths[key].name) == digest(paths[key]), f"Changed Resolve {key}")
        for key in STEMS:
            original = local(self.base, self.out["stems"][key])
            self.check(digest(pack / "stems" / (key + ".wav")) == digest(original), f"Changed Resolve {key}")
        return {"formats": list(paths), "media_references": {k: len(v) for k, v in refs.items()}}

    def qc(self):
        qc = read(self.base / "QC/qc_report.json")
        self.check(qc["ok"] and not qc["errors"] and qc["container"]["full_decode_ok"], "QC failed")
        self.check(local(self.base, qc["container"]["master_mp4"]) == self.output("master_mp4")
                   and qc["container"]["nb_read_frames"] == self.frames, "QC refers to a different master")
        for ref in qc["proof_sheets"].values():
            self.check(local(self.base, ref).stat().st_size > 0, f"Empty QC sheet {ref}")
        summary = self.base / "delivery.json"
        if summary.exists():
            delivery = read(summary)
            self.check(delivery["ok"] and not delivery.get("changed_sources"), "Delivery failed")
            if delivery.get("master_sha256"):
                self.check(delivery["master_sha256"] == self.data["master_mp4"]["sha256"], "Master changed")
        return {"ok": qc["ok"], "warnings": qc["warnings"], "lufs": qc["audio"]["integrated_lufs"],
                "true_peak_dbtp": qc["audio"]["true_peak_dbtp"], "asr": qc.get("asr")}

    def verify(self):
        started = time.monotonic()
        self.check(self.ir["fps"] == 24 and self.frames > 0 and abs(self.duration-self.ir["duration_s"]) < .001,
                   "Expected a positive 24 fps timeline with matching duration")
        for key in ("master_mp4", "clean_mp4", "stems", "sources", "subtitles", "nle", "qc"):
            try:
                self.data[key] = self.movie(key) if key.endswith("_mp4") else getattr(self, key)()
            except Exception as exc:
                self.errors.append(f"{key}: {type(exc).__name__} {exc}")
        if "master_mp4" in self.data and "clean_mp4" in self.data:
            self.check(self.data["master_mp4"]["pcm_hash"] == self.data["clean_mp4"]["pcm_hash"],
                       "Decoded master and clean audio differ")
        self.data.update(ok=not self.errors, verification_seconds=round(time.monotonic()-started, 3))
        return self.data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edits", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-single-engine", action="store_true", help="For independent H3/Flow-only tests")
    args = parser.parse_args()
    config = load_config()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = args.output.open("x", encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))
    with out:
        items = []
        for ir in args.edits:
            try:
                item = Audit(ir.resolve(strict=True), config, args.allow_single_engine).verify()
            except Exception as exc:
                item = {"edit_ir": str(ir), "ok": False, "errors": [f"{type(exc).__name__} {exc}"]}
            items.append(item)
            print("PASS" if item["ok"] else "FAIL", ir, *item["errors"], sep="\n")
        ok = all(item["ok"] for item in items)
        json.dump({"ok": ok, "deliveries": items}, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
