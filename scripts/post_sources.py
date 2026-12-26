"""Resolve H3, Drama Studio and Flow edits without loading either generator."""
from fractions import Fraction
import json
import re
from pathlib import Path

from post_edit import FPS, XFADE_TRANSITION_MAP, inspect, require, _parse_transition_in
from qa_media import file_hash


def nearest_aspect(width, height):
    ratios = {"16:9": 16/9, "9:16": 9/16, "2.39:1": 2.39, "1:1": 1, "4:5": 4/5}
    return min(ratios, key=lambda label: abs(width/height - ratios[label]))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def flow_take(path):
    """Pin an active Flow alias to its immutable take for subsequent NLE relinks."""
    if path.parent.name != "takes":
        return path, {}
    run = path.parent.parent
    receipt = run / "receipts" / (path.stem + ".json")
    if not receipt.is_file():
        return path, {}
    record = read(receipt)
    digest = record["sha256"]
    require(file_hash(path) == digest, f"Flow receipt mismatch: {path}")
    selected = record.get("selected_take")
    if "takes" in record:
        take = next((t for t in record["takes"] if t["take_number"] == selected), None)
        require(take and take.get("status") != "rejected" and take["sha256"] == digest,
                f"Invalid selected take: {receipt}")
        path = (run / take["file"]).resolve(strict=True)
        require(path.is_relative_to(run / "takes"), f"Invalid take path: {path}")
    return path, dict(receipt=str(receipt), selected_take=selected, model=record.get("model"), sha256=digest)


def drama_clip(row, cursor):
    src = row["source"]
    first, end = row.get("trim_start_frame", 0), row["trim_end_frame_exclusive"]
    require(type(first) is int and type(end) is int and 0 <= first < end, "Invalid Drama Studio trim")
    require(row.get("timeline_start_frame", cursor) == cursor and
            row.get("timeline_end_frame_exclusive", cursor + end - first) == cursor + end - first,
            f"Non-contiguous Drama Studio edit: {row['shot_id']}")
    return dict(row, id=row["shot_id"], src=src["path"], sha256=src["sha256"],
                in_frame=first, out_frame=end, crop_box=row.get("crop_xywh"))


def _h3_hook_intent(base, clip, path):
    """Only inherit timing and public rule IDs from a matched, local H3 preflight."""
    if "run" in clip:
        directory = (base / clip["run"]).resolve()
        report = directory / "preflight.json"
    elif "checkpoint" in clip:
        # The preview made the creative decision. Resume uses the frozen conditioning.
        directory = (base / clip["checkpoint"] / "preview").resolve()
        report = directory / "preflight.json"
        if not report.is_file():
            from config_loader import load_config, resolve_repo_path
            location = read(directory / "result.json").get("evidence_dir")
            if not location:
                return None
            allowed = (resolve_repo_path(load_config()["runtime_dir"]) / "h3-staged").resolve()
            directory = Path(location).resolve()
            if not directory.is_relative_to(allowed):
                return None
            report = directory / "preflight.json"
    else:
        directory = path.parent
        report = path.with_suffix(".preflight.json")
        if not report.is_file():
            if directory.name == "candidates" and path.name.startswith("pass2"):
                directory = directory.parent
            elif not (directory / "preflight.json").is_file() or len(list(directory.glob("*.mp4"))) != 1:
                return None
            report = directory / "preflight.json"
    if not report.is_file() or not report.resolve().is_relative_to(directory):
        return None
    data = read(report)
    review = data.get("knowledge_review") if isinstance(data, dict) else None
    hooks = review.get("hooks") if isinstance(review, dict) else None
    if hooks is False or (isinstance(hooks, dict) and hooks.get("enabled") is False):
        return False
    if not isinstance(hooks, dict) or hooks.get("role") not in ("opening", "middle", "ending", "bridge"):
        return None
    cues = []
    for cue in hooks.get("cues") or []:
        if not isinstance(cue, dict):
            continue
        a, b = cue.get("start"), cue.get("end")
        if type(a) in (int, float) and type(b) in (int, float) and 0 <= a < b <= 3600:
            for key in ("ref", "pairing"):
                ref = cue.get(key)
                if isinstance(ref, str) and re.fullmatch(r"DH-[A-Z0-9-]{1,48}", ref):
                    event = dict(ref=ref, start=a, end=b)
                    if event not in cues:
                        cues.append(event)
    intent = dict(role=hooks["role"], source_time=True, cues=cues)
    if hooks.get("audio_allowed") is False:
        intent["audio_allowed"] = False
    return intent


def prepare(timeline):
    doc = read(timeline)
    require(isinstance(doc, dict), "Expected a timeline object")
    require(Fraction(str(doc.get("fps", FPS))) == FPS, "Delivery timeline must be 24 fps")
    keys = [k for k in ("clips", "shots", "timeline") if k in doc]
    require(len(keys) == 1, "Specify exactly one of clips, shots or timeline")
    rows = doc.pop(keys[0])
    require(isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows),
            "Expected a nonempty list of shots")
    drama = keys[0] == "timeline" or ("source" in rows[0] and "shot_id" in rows[0])
    shots = keys[0] == "shots"
    if drama and "target_size" in doc:
        size = doc["target_size"]
        if isinstance(size, str):
            size = list(map(int, size.lower().split("x")))
        doc["width"], doc["height"] = size
    base = timeline.parent
    cache = {}
    clips = []
    total = 0
    for i, raw in enumerate(rows):
        c = drama_clip(raw, total) if drama else dict(raw)
        sid = c.setdefault("id", f"S{i+1:02d}")
        require(isinstance(sid, str) and sid.strip(), "Expected nonempty clip id")
        native_h3 = shots or drama or any(k in c for k in ("run", "checkpoint", "file"))
        engine = c.get("engine", doc.get("engine", "h3" if native_h3 else "flow"))
        require(engine in ("h3", "flow"), f"{sid}: engine must be h3 or flow")
        if shots:
            require("src" not in c and not any(k in c for k in ("in_frame", "out_frame")),
                    f"{sid}: use H3 shots file/run/checkpoint and frame in/out")
            c["in_frame"] = c.pop("in", 0)
            if "out" in c:
                c["out_frame"] = c.pop("out")
        if "scene" in c:
            c.setdefault("scene_id", c["scene"])
        inputs = [k for k in ("src", "file", "run", "checkpoint") if k in c]
        require(len(inputs) == 1, f"{sid}: provide one local media source")
        if inputs[0] in ("run", "checkpoint"):
            require(engine == "h3", f"{sid}: H3 run/checkpoint only")
            from review_sequence import source
            c["src"] = source(base, c)["file"]
        else:
            c["src"] = c[inputs[0]]
        path = (base / c["src"]).resolve(strict=True)
        require(path.is_file(), f"Missing source: {path}")
        path, receipt = flow_take(path) if engine == "flow" else (path, {})
        if (engine == "h3" and "hooks" not in c and c.get("knowledge") is not False
                and doc.get("knowledge") is not False and doc.get("hooks") is not False):
            intent = _h3_hook_intent(base, c, path)
            if intent is not None:
                c["hooks"] = intent
        if path not in cache:
            video, audio, duration = inspect(path, decode=True)
            cache[path] = video, audio, duration, file_hash(path)
        video, audio, duration, digest = cache[path]
        for spec in (c, receipt):
            if "sha256" in spec:
                require(str(spec["sha256"]).lower() == digest, f"{sid}: SHA-256 mismatch for {path}")
        rate = Fraction(video["avg_frame_rate"])
        require(rate > 0, f"{sid}: invalid source frame rate")
        c["src"] = str(path)
        c["origin"] = dict(receipt, engine=engine, path=str(path), sha256=digest,
                           fps=str(rate), sample_rate=int(audio["sample_rate"]) if audio else None)
        if c.get("video_override"):
            ov = c["video_override"]
            ov = {"src": ov} if isinstance(ov, str) else dict(ov)
            picture = (base / ov["src"]).resolve(strict=True)
            pic_engine = ov.get("engine", engine)
            require(pic_engine in ("h3", "flow"), f"{sid}: invalid override engine")
            picture, pin = flow_take(picture) if pic_engine == "flow" else (picture, {})
            pic_hash = file_hash(picture)
            require(pin.get("sha256", pic_hash) == pic_hash and ov.get("sha256", pic_hash) == pic_hash,
                    f"{sid}: video_override SHA-256 mismatch")
            c["video_override"] = dict(ov, src=str(picture))
            c["origin"]["video_override"] = dict(pin, engine=pic_engine, path=str(picture), sha256=pic_hash)
        if drama and c.get("crop_box") is not None:
            x, y, w, h = c["crop_box"]
            require(all(type(n) is int and n % 2 == 0 for n in (x, y, w, h)) and
                    min(x, y) >= 0 and min(w, h) >= 16 and x+w <= video["width"] and y+h <= video["height"],
                    f"{sid}: invalid Drama Studio crop")
        if "in_frame" in c or "out_frame" in c:
            require("in" not in c and "out" not in c, f"{sid}: do not mix frames with seconds")
            require(rate == FPS, f"{sid}: frame trims require a 24 fps source, use seconds for other rates")
            count = int(video["nb_read_frames"])
            first, end = c.pop("in_frame", 0), c.pop("out_frame", count)
            require(type(first) is int and type(end) is int and 0 <= first < end <= count,
                    f"{sid}: invalid frame range [{first},{end})")
            c["in"], c["out"] = first / FPS, end / FPS
        if "frames" not in c:
            end_s = float(c.get("out", video.get("duration", duration)))
            c["frames"] = round((end_s - float(c.get("in", 0))) * FPS)
        require(type(c["frames"]) is int and c["frames"] > 0, f"{sid}: invalid frames")
        transition = _parse_transition_in(c.get("transition_in"), i)
        overlap = transition["frames"] if transition["type"] in XFADE_TRANSITION_MAP else 0
        total += c["frames"] - overlap
        clips.append(c)

    require(doc.get("total_frames", total) == total, f"Expected {total} frames after overlaps")
    doc.update(clips=clips, total_frames=total, fps=FPS)
    if "aspect_ratio" not in doc:
        width, height = doc.get("width"), doc.get("height")
        if width and height:
            doc["aspect_ratio"] = nearest_aspect(width, height)
        elif shots or drama or clips[0]["origin"]["engine"] == "h3":
            v = next(iter(cache.values()))[0]
            doc["aspect_ratio"] = nearest_aspect(v["width"], v["height"])
    require(isinstance(doc.get("post", {}), dict), "post must be an object")
    if any(c["origin"].get("video_override", c["origin"])["engine"] == "h3" for c in clips):
        doc.setdefault("post", {}).setdefault("clean_veo", False)
    return doc
