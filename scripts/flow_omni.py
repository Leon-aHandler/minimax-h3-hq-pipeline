"""Offline shot preparation, commercial lint, multi-take versioning, and receipt tracking for Google Flow."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_commercial_lint as commercial_lint
import qa_media as qa
from config_loader import REPO_ROOT, resolve_repo_path
from dialogue_direction import flow_shot
from film_school import flow_direction
import kb_workflow


SUPPORTED_ASPECT_RATIOS: dict[str, float] = {
    "9:16": 9.0 / 16.0,
    "16:9": 16.0 / 9.0,
    "2.39:1": 2.39,
    "1.85:1": 1.85,
    "4:5": 4.0 / 5.0,
    "1:1": 1.0,
}

SUPPORTED_FPS: set[int] = {24, 25, 30, 48, 50, 60}
_MODEL_PATTERN = re.compile(r"^(?:Omni|Veo)\b.{0,60}$", re.IGNORECASE)
# Canonical JSON digest of the released EP03 workflow. An edited copy is a new project.
_FROZEN_EP03 = "bf15ac4aed4ce9fd8ff1f9392180c24ce232f18649477ecf3026e6f0070f91e7"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def save(path, data, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "record"
        temp.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        if exclusive:
            os.link(temp, path)
        else:
            temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def _aspect_ratio_value(ratio: str) -> float:
    require(isinstance(ratio, str) and ratio in SUPPORTED_ASPECT_RATIOS,
            f"Unsupported aspect ratio {ratio!r}. Choose one of: {', '.join(SUPPORTED_ASPECT_RATIOS)}")
    return SUPPORTED_ASPECT_RATIOS[ratio]


def _validate_dimensions(ratio: str, width: Any, height: Any = None) -> tuple[int, int]:
    require(type(width) is int and width > 0, "Invalid width")
    ar = _aspect_ratio_value(ratio)
    if ratio == "9:16":
        require(width % 18 == 0, "Invalid width")
        expected_h = width * 16 // 9
    else:
        require(width >= 64 and width % 2 == 0, "Width must be an even integer >= 64")
        expected_h = max(2, 2 * round((width / ar) / 2))
    if height is not None:
        require(type(height) is int and height >= 64 and height % 2 == 0, "Height must be an even integer >= 64")
        require(abs((width / height) / ar - 1.0) < 0.03, f"Dimensions {width}x{height} do not match {ratio}")
        return width, height
    return width, expected_h


def _validate_model(model: Any) -> str:
    require(isinstance(model, str) and bool(_MODEL_PATTERN.fullmatch(model.strip())),
            f"Unsupported Flow model {model!r}. Expected Omni or Veo model (e.g. 'Omni 1.2 Flash', 'Veo 3.1').")
    return model.strip()


def _link_active(target: Path, active_link: Path) -> None:
    """Atomically point active_link at immutable target via hard link without mutating prior targets."""
    active_link.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=active_link.parent) as tmp:
        staged = Path(tmp) / active_link.name
        os.link(target, staged)
        staged.replace(active_link)


def _normalize_takes(record: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Return take ledger list, transparently upgrading legacy single-take receipts."""
    if isinstance(record.get("takes"), list):
        return [dict(t) for t in record["takes"]]
    if "sha256" in record:
        return [{
            "take_number": 1,
            "file": f"takes/{key}.mp4",
            "sha256": record["sha256"],
            "width": record.get("width"),
            "height": record.get("height"),
            "frames": record.get("frames"),
            "fps": record.get("fps"),
            "seconds": record.get("seconds"),
            "sample_rate": record.get("sample_rate"),
            "channels": record.get("channels"),
            "full_decode": record.get("full_decode", True),
            "decode_check_seconds": record.get("decode_check_seconds"),
            "ingested_utc": record.get("ingested_utc"),
            "actual_credits": record.get("actual_credits"),
            "note": record.get("note", ""),
            "take_note": record.get("take_note", ""),
            "reject_reason": record.get("reject_reason", ""),
            "status": "active",
        }]
    return []


def _receipt_total_credits(record: dict[str, Any], key: str) -> float | None:
    if isinstance(record.get("takes"), list):
        vals = [float(t["actual_credits"]) for t in record["takes"] if t.get("actual_credits") is not None]
        return float(sum(vals)) if vals else None
    val = record.get("actual_credits")
    return float(val) if val is not None else None


def _all_receipt_hashes(root: Path, *, exclude_shot: str | None = None) -> dict[str, str]:
    """Map every known ingested take sha256 to its owning shot ID."""
    seen: dict[str, str] = {}
    rec_dir = root / "receipts"
    if not rec_dir.is_dir():
        return seen
    for other in rec_dir.glob("*.json"):
        if exclude_shot is not None and other.stem == exclude_shot:
            continue
        r = read(other)
        for t in _normalize_takes(r, other.stem):
            if t.get("sha256"):
                seen[t["sha256"]] = other.stem
        if r.get("sha256"):
            seen[r["sha256"]] = other.stem
    return seen


def _load_optional_json(value: Any, base_dir: Path) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        cand = Path(value)
        resolved = cand if cand.is_absolute() else (base_dir / cand).resolve()
        if resolved.is_file():
            return read(resolved)
        repo_cand = resolve_repo_path(value)
        if repo_cand.is_file():
            return read(repo_cand)
    return None


def _reference_hashes(images):
    return {
        k: ([x["sha256"] for x in v] if isinstance(v, list) else v["sha256"])
        for k, v in images.items()
    }


def _base_shot(wf, shot, look_bible):
    # A local question or review must never enter a native prompt compiler.
    shot = {k: v for k, v in shot.items() if k != "knowledge"}
    shot = flow_direction(shot, wf.get("film"))
    shot = flow_shot(shot, wf.get("performance"))
    if wf.get("compile_with_look_bible") and isinstance(look_bible, dict):
        prompt = commercial_lint.compile_flow_prompt(shot, look_bible, style_prefix=wf.get("style", ""))
    else:
        prompt = " ".join([wf.get("style", "").strip(), shot["prompt"].strip()]).strip()
    return dict(shot, prompt=prompt)


def _verify_workflow(wf, previous):
    require(previous["workflow_hash"] == digest(wf)
            and set(previous["jobs"]) == {s["id"] for s in wf["shots"]},
            "Run already has a different plan. Use a new --run.")


def compile_plan(wf, refs, *, look_bible: dict[str, Any] | None = None,
                 no_knowledge: bool = False, previous_plan: dict[str, Any] | None = None):
    """Resolve new directions before hashing. Revalidate an existing run without searching again."""
    if previous_plan is not None:
        _verify_workflow(wf, previous_plan)
    model = _validate_model(wf.get("model", "Omni 1.2 Flash"))
    ratio = str(wf.get("aspect_ratio") or wf.get("ratio") or "9:16")
    target_ar = _aspect_ratio_value(ratio)
    fps = wf.get("fps", 24)
    require(type(fps) is int and fps in SUPPORTED_FPS, f"Unsupported fps {fps!r}; expected one of {sorted(SUPPORTED_FPS)}")
    _validate_dimensions(ratio, wf.get("width"), wf.get("height"))
    require(type(wf["total_frames"]) is int and wf["total_frames"] > 0, "Invalid frame count")
    budget_cap = wf.get("budget_cap_credits")
    if budget_cap is not None:
        require(type(budget_cap) in (int, float) and math.isfinite(budget_cap) and budget_cap > 0, "Invalid budget_cap_credits")

    jobs, used, requests = {}, set(), {}
    adviser = kb_workflow.Adviser()
    default_request = wf.get("knowledge", digest(wf) != _FROZEN_EP03)
    look_hash = digest(look_bible) if look_bible is not None else None

    for s in wf["shots"]:
        key = s["id"]
        require(
            re.fullmatch(r"[A-Za-z0-9_-]{1,40}", key)
            and key.lower() not in used
            and not re.fullmatch(r"con|prn|aux|nul|com\d|lpt\d", key, re.I),
            f"Unsafe/duplicate shot {key}",
        )
        used.add(key.lower())
        shot_model = _validate_model(s.get("model", model))
        require(type(s["seconds"]) is int and s["seconds"] > 0 and s["prompt"].strip() and s["edits"], key)
        images = {}
        for role in ("start", "end"):
            if role not in s:
                continue
            p = (refs / s[role]).resolve(strict=True)
            require(p.is_relative_to(refs.resolve()) and p.is_file(), f"Invalid {role} for {key}")
            with Image.open(p) as im:
                im_ar = im.width / im.height
                require(abs(im_ar / target_ar - 1.0) < 0.03,
                        f"Expected {ratio} reference (got {im.width}x{im.height}): {p}")
                im.verify()
            images[role] = {"path": str(p), "sha256": qa.file_hash(p)}
        require("end" not in images or "start" in images, f"{key} missing first frame")

        ingredients = s.get("ingredient_refs") or s.get("ingredients") or []
        if ingredients:
            require(isinstance(ingredients, list) and len(ingredients) <= 3,
                    f"{key} exceeds Google Flow's 3-ingredient limit")
            ing_records = []
            for item in ingredients:
                ip = (refs / str(item)).resolve(strict=True)
                require(ip.is_relative_to(refs.resolve()) and ip.is_file(), f"Invalid ingredient for {key}: {item}")
                with Image.open(ip) as im:
                    im.verify()
                ing_records.append({"path": str(ip), "sha256": qa.file_hash(ip)})
            images["ingredients"] = ing_records

        for edit in s["edits"]:
            a, b = edit["in"], edit["out"]
            require(0 <= a < b <= s["seconds"] and type(edit["frames"]) is int and edit["frames"] > 0, key)
            last = a
            for t, u, line in edit.get("subs", []):
                require(last <= t < u <= b and line.strip(), f"Invalid subtitles in {key}")
                last = u

        require("knowledge_review" not in s, "knowledge_review belongs to the local plan only")
        require("look_bible_hash" not in s, "look_bible_hash belongs to the local plan only")
        if previous_plan is not None:
            old = previous_plan["jobs"][key]
            if "look_bible_hash" in old:
                same_look = old["look_bible_hash"] == look_hash
            else:
                # Inline looks are covered by the workflow hash. Legacy external looks
                # had no digest, so only their compiled prompt can be compared.
                inline = isinstance(look_bible, dict) and look_bible == wf.get("look_bible")
                same_look = inline or not wf.get("compile_with_look_bible") or (
                    _base_shot(wf, s, look_bible)["prompt"] == old["prompt"]
                )
            require(same_look, "Look Bible changed. Use a new --run.")
            require(old["id"] == key and _reference_hashes(old["reference_files"]) == _reference_hashes(images),
                    "Existing references changed. Use a new --run.")
            jobs[key] = old
        else:
            request = False if no_knowledge else s.get("knowledge", default_request)
            disabled = {field: False for field in ("film", "performance") if s.get(field, wf.get(field)) is False}
            disabled["hooks"] = s.get("hooks", wf.get("hooks", True))
            requests[key] = (request, disabled)
            job = _base_shot(wf, s, look_bible)
            job.update(model=shot_model, ratio=ratio, outputs=1, reference_files=images)
            if look_bible is not None or wf.get("compile_with_look_bible"):
                job["look_bible_hash"] = look_hash
            if fps != 24:
                job["fps"] = fps
            jobs[key] = job

    require(sum(e["frames"] for j in jobs.values() for e in j["edits"]) == wf["total_frames"],
            "Timeline total differs from total_frames")
    for position, (key, job) in enumerate(jobs.items()):
        if previous_plan is None and requests[key][0] is not False:
            request, disabled = requests[key]
            context = dict(job, **disabled)
            context.update(_hook_index=position, _hook_count=len(jobs))
            job["prompt"], sheet = kb_workflow.flow_create(adviser, request, context)
            if sheet:
                job["knowledge_review"] = sheet

        # Only the final native request and source hashes determine the receipt identity.
        spec = {k: job[k] for k in ("model", "ratio", "seconds", "outputs", "prompt")}
        if fps != 24:
            spec["fps"] = fps
        fingerprint = digest([spec, _reference_hashes(job["reference_files"])])
        if previous_plan is not None:
            require(job["fingerprint"] == fingerprint, f"Saved request for {key} changed. Use a new --run.")
        else:
            job["fingerprint"] = fingerprint
    return jobs


def plan_timeline(jobs, width, subset=None, *, aspect_ratio="9:16", height=None, fps=24):
    clips = []
    for k, j in jobs.items():
        if subset is None or k in subset:
            for edit in j["edits"]:
                clip = {**edit, "src": f"takes/{k}.mp4"}
                plan = j.get("knowledge_review", {}).get("hooks")
                if plan is not None:
                    clip["hooks"] = kb_workflow.drama_hooks.carry(
                        plan, edit["in"], edit["out"], edit["frames"]/fps)
                    if "has_dialogue" in j:
                        clip.setdefault("has_dialogue", j["has_dialogue"])
                else:
                    clip["hooks"] = False
                clips.append(clip)
    edl: dict[str, Any] = dict(width=width, total_frames=sum(c["frames"] for c in clips), clips=clips)
    if aspect_ratio != "9:16":
        _, h = _validate_dimensions(aspect_ratio, width, height)
        edl["height"] = h
        edl["aspect_ratio"] = aspect_ratio
    if fps != 24:
        edl["fps"] = fps
    return edl


def state(root, job):
    key = job["id"]
    media = root / "takes" / (key + ".mp4")
    pending = root / "pending" / (key + ".json")
    receipt = root / "receipts" / (key + ".json")
    if receipt.is_file():
        r = read(receipt)
        if r["fingerprint"] != job["fingerprint"]:
            return "changed", r
        # Check if an explicit retake reservation is actively pending after current take count
        takes = _normalize_takes(r, key)
        if pending.is_file():
            pr = read(pending)
            if pr.get("retake") and pr.get("fingerprint") == job["fingerprint"] and pr.get("after_take_count") == len(takes):
                return "pending", {**r, "pending_retake": pr}
        if r.get("selected_take") is None and "takes" in r:
            return "rejected", r
        if not media.is_file() or qa.file_hash(media) != r["sha256"]:
            return "verify", r
        return "received", r
    if pending.is_file():
        r = read(pending)
        if r["fingerprint"] != job["fingerprint"]:
            return "changed", r
        return "pending", r
    return ("verify" if media.exists() else "ready"), {}


def claim(root, job, credits, *, retake=False, note=""):
    status, existing = state(root, job)
    if retake:
        require(status in ("ready", "received", "rejected"),
                f"Cannot reserve retake while state is {status!r}. Check Flow before retrying.")
        takes = _normalize_takes(existing, job["id"]) if existing else []
        payload = dict(
            fingerprint=job["fingerprint"],
            reserved_utc=now(),
            quoted_credits=credits,
            retake=True,
            after_take_count=len(takes),
            note=note,
        )
        save(root / "pending" / (job["id"] + ".json"), payload, exclusive=(status == "ready"))
        return payload
    require(status in ("ready", "rejected"), "Already reserved or received. Check Flow before retrying.")
    payload = dict(fingerprint=job["fingerprint"], reserved_utc=now(), quoted_credits=credits)
    if note:
        payload["note"] = note
    save(root / "pending" / (job["id"] + ".json"), payload, exclusive=(status == "ready"))
    return payload


def evidence(source, expected_ratio="9:16"):
    started = time.perf_counter()
    require(source.is_file() and source.suffix.lower() == ".mp4", "Expected a downloaded MP4")
    target_ar = _aspect_ratio_value(expected_ratio)
    info = qa.probe(source)
    v = qa.source_video(info)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    require(a and int(a.get("nb_read_frames", 0)) > 0, "Missing native audio. Check the Flow download.")
    w, h = qa.size(info)
    require(abs((w / h) / target_ar - 1.0) < 0.03,
            f"Expected {expected_ratio} video, got {w}x{h}")
    frames = int(v["nb_read_frames"])
    require(frames > 0, "No decoded frames")
    qa.ff("-protocol_whitelist", "file", "-threads", 2, "-i", source, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-")
    result: dict[str, Any] = dict(
        sha256=qa.file_hash(source),
        width=w,
        height=h,
        frames=frames,
        fps=v["avg_frame_rate"],
        seconds=float(v.get("duration", info["format"]["duration"])),
        sample_rate=int(a["sample_rate"]),
        channels=a["channels"],
        full_decode=True,
        decode_check_seconds=round(time.perf_counter() - started, 3),
    )
    for field in ("color_range", "color_space", "color_transfer", "color_primaries"):
        if v.get(field) is not None:
            result[field] = v[field]
    if v.get("color_space") == "smpte170m" or v.get("color_transfer") == "iec61966-2-1":
        result["color_warning"] = (
            f"Hybrid Flow color tags ({v.get('color_range')}/{v.get('color_space')}/{v.get('color_transfer')}/{v.get('color_primaries')}); "
            "conform to BT.709 via flow_omni_edit.py --profile pro."
        )
    return result


def _materialize_legacy_take_one(root: Path, key: str, existing: dict[str, Any]) -> list[dict[str, Any]]:
    """Ensure take-01 exists as an immutable versioned file under takes/<ID>/ before adding take-02."""
    takes = _normalize_takes(existing, key)
    if not takes:
        return []
    takes_dir = root / "takes" / key
    takes_dir.mkdir(parents=True, exist_ok=True)
    legacy_active = root / "takes" / (key + ".mp4")
    if takes[0]["file"] == f"takes/{key}.mp4" and legacy_active.is_file():
        v1 = takes_dir / "take-01.mp4"
        if not v1.exists():
            os.link(legacy_active, v1)
        takes[0]["file"] = f"takes/{key}/take-01.mp4"
    return takes


def ingest(root, job, source, credits, note="", *, take_note="", reject_reason=""):
    key = job["id"]
    status, existing = state(root, job)
    dest = root / "takes" / (key + ".mp4")
    rec = root / "receipts" / (key + ".json")

    require(status != "changed", "Prompt or reference changed. Use a separate run directory.")
    if rec.exists() and status == "verify":
        raise ValueError("Receipt exists but its file is missing or changed. Restore original file first.")

    sha = qa.file_hash(source)

    # Idempotency check: re-ingesting the exact same file for the same shot returns the existing receipt.
    if rec.exists():
        existing_takes = _normalize_takes(existing, key)
        if existing.get("sha256") == sha or any(t.get("sha256") == sha for t in existing_takes):
            return existing

    # Prevent accidental reuse of the same take across different shots.
    other_hashes = _all_receipt_hashes(root, exclude_shot=key)
    require(sha not in other_hashes, f"Take already used by {other_hashes.get(sha)}. Reuse it in the edit instead.")

    takes_dir = root / "takes" / key
    takes_dir.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)

    prior_takes = _materialize_legacy_take_one(root, key, existing) if rec.exists() else []
    next_num = (max((int(t.get("take_number", 0)) for t in prior_takes), default=0)) + 1
    rel_take_file = f"takes/{key}/take-{next_num:02d}.mp4"
    take_path = root / rel_take_file

    with tempfile.TemporaryDirectory(dir=takes_dir) as tmp:
        copy = Path(tmp) / "take.mp4"
        shutil.copyfile(source, copy)
        expected_ratio = job.get("ratio", "9:16")
        info = evidence(copy) if expected_ratio == "9:16" else evidence(copy, expected_ratio=expected_ratio)
        require(sha == info["sha256"], "Download changed while reading")
        if not rec.exists() and dest.exists():
            require(sha == qa.file_hash(dest), "Untracked local take differs. Check it before replacing.")
        os.link(copy, take_path)

    ingested_ts = now()
    is_rejected = bool(reject_reason.strip())
    take_entry: dict[str, Any] = {
        "take_number": next_num,
        "file": rel_take_file,
        **info,
        "ingested_utc": ingested_ts,
        "actual_credits": credits,
        "note": note,
        "take_note": take_note,
        "reject_reason": reject_reason.strip(),
        "status": "rejected" if is_rejected else "active",
    }
    if abs(info["seconds"] - job["seconds"]) > 0.1:
        take_entry["review"] = "Length differs from plan. Confirm timing before editing."

    if not is_rejected:
        for t in prior_takes:
            if t.get("status") == "active":
                t["status"] = "archived"
        _link_active(take_path, dest)

    all_takes = [*prior_takes, take_entry]
    total_credits = float(sum(float(t.get("actual_credits") or 0) for t in all_takes))

    if is_rejected and rec.exists() and existing.get("selected_take") is not None:
        # Preserve current active take while logging rejected retake in ledger.
        record = {
            **existing,
            "takes": all_takes,
            "take_count": len(all_takes),
            "total_credits": total_credits,
        }
        record.pop("pending_retake", None)
    elif is_rejected:
        # First take ingested directly as rejected; no active take yet.
        pending_meta = {k: v for k, v in existing.items() if k in ("reserved_utc", "quoted_credits")}
        record = {
            **pending_meta,
            "fingerprint": job["fingerprint"],
            "model": job["model"],
            "ingested_utc": ingested_ts,
            "selected_take": None,
            "take_count": len(all_takes),
            "total_credits": total_credits,
            "actual_credits": credits,
            "note": note,
            "takes": all_takes,
        }
    else:
        pending_meta = {k: v for k, v in existing.items() if k in ("reserved_utc", "quoted_credits")}
        record = {
            **pending_meta,
            **info,
            "fingerprint": job["fingerprint"],
            "model": job["model"],
            "ingested_utc": ingested_ts,
            "actual_credits": credits,
            "note": note,
            "take_note": take_note,
            "selected_take": next_num,
            "take_count": len(all_takes),
            "total_credits": total_credits,
            "takes": all_takes,
        }
        if "review" in take_entry:
            record["review"] = take_entry["review"]

    save(rec, record, exclusive=not rec.exists())
    return record


def select_take(root: Path, job: dict[str, Any], take_number: int, *, reject_reason: str = "") -> dict[str, Any]:
    """Switch a shot's active take to an existing immutable versioned take without re-ingesting."""
    key = job["id"]
    rec_path = root / "receipts" / (key + ".json")
    require(rec_path.is_file(), f"No ingested takes for shot {key}")
    existing = read(rec_path)
    require(existing["fingerprint"] == job["fingerprint"], "Prompt or reference changed. Use a separate run directory.")
    takes = _materialize_legacy_take_one(root, key, existing)
    chosen = next((t for t in takes if int(t.get("take_number", -1)) == take_number), None)
    require(chosen is not None, f"Take {take_number} not found for shot {key} (available: {[t['take_number'] for t in takes]})")

    take_path = (root / chosen["file"]).resolve(strict=True)
    require(take_path.is_file() and qa.file_hash(take_path) == chosen["sha256"],
            f"Take {take_number} file is missing or hash-mismatched: {take_path}")

    for t in takes:
        if int(t["take_number"]) == take_number:
            t["status"] = "active"
            t["reject_reason"] = ""
        elif t.get("status") == "active":
            if reject_reason.strip():
                t["status"] = "rejected"
                t["reject_reason"] = reject_reason.strip()
            else:
                t["status"] = "archived"

    _link_active(take_path, root / "takes" / (key + ".mp4"))

    media_fields = ("sha256", "width", "height", "frames", "fps", "seconds", "sample_rate",
                    "channels", "full_decode", "decode_check_seconds",
                    "color_range", "color_space", "color_transfer", "color_primaries", "color_warning")
    record = {**existing}
    record.pop("review", None)
    for field in media_fields:
        if field in chosen:
            record[field] = chosen[field]
        else:
            record.pop(field, None)
    if "review" in chosen:
        record["review"] = chosen["review"]
    record["selected_take"] = take_number
    record["take_count"] = len(takes)
    record["takes"] = takes
    record["total_credits"] = float(sum(float(t.get("actual_credits") or 0) for t in takes))
    record["actual_credits"] = chosen.get("actual_credits")
    record["note"] = chosen.get("note", "")
    record["take_note"] = chosen.get("take_note", "")
    save(rec_path, record)
    return record


def _shot_qc_tag(root: Path, key: str, record: dict[str, Any]) -> str:
    active_sha = record.get("sha256")
    qa_dir = root / "qa" / key
    if not active_sha or not qa_dir.is_dir():
        return "unreviewed"
    tags = []
    if (qa_dir / "contact.jpg").is_file() and (qa_dir / "detail-100pct.png").is_file():
        tags.append("vis")
    asr_ok = 0
    asr_stale = 0
    for engine in ("sensevoice", "whisper"):
        p = qa_dir / f"pass1-{engine}-blind.json"
        if p.is_file():
            try:
                if read(p).get("input_sha256") == active_sha:
                    asr_ok += 1
                else:
                    asr_stale += 1
            except (OSError, ValueError):
                pass
    if asr_ok:
        tags.append(f"asr{asr_ok}/2")
    elif asr_stale:
        tags.append("asr-stale")
    if record.get("review"):
        tags.append("len!")
    if record.get("color_warning"):
        tags.append("bt601!")
    return ",".join(tags) if tags else "unreviewed"


def build_status_report(root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    jobs = plan["jobs"]
    budget_cap = plan.get("budget_cap_credits")
    default_model = plan.get("model", "Omni 1.2 Flash")
    rows = []
    total_spent = 0.0
    total_estimated_remaining = 0.0
    total_takes = 0
    received_count = 0

    for k, j in jobs.items():
        st, rec = state(root, j)
        takes = _normalize_takes(rec, k) if rec else []
        take_cnt = len(takes)
        active_take = rec.get("selected_take", 1 if (st == "received" and take_cnt) else None)
        spent = _receipt_total_credits(rec, k) if rec else None
        if spent is not None:
            total_spent += spent
        total_takes += take_cnt
        if st == "received":
            received_count += 1
        elif st in ("ready", "rejected"):
            total_estimated_remaining += commercial_lint._estimate_shot_credits(j, default_model)
        qc_tag = _shot_qc_tag(root, k, rec) if st == "received" else "-"
        rows.append({
            "id": k,
            "status": st,
            "seconds": j["seconds"],
            "title": j["title"],
            "takes_count": take_cnt,
            "active_take": active_take,
            "active_credits": rec.get("actual_credits"),
            "quoted_credits": rec.get("quoted_credits"),
            "shot_total_credits": spent,
            "qc": qc_tag,
        })

    budget_remaining = (round(float(budget_cap) - total_spent, 2) if budget_cap is not None else None)
    return {
        "name": plan.get("name", ""),
        "aspect_ratio": plan.get("aspect_ratio", "9:16"),
        "model": default_model,
        "shots_total": len(jobs),
        "shots_received": received_count,
        "takes_total": total_takes,
        "credits_spent": round(total_spent, 2),
        "estimated_remaining_credits": round(total_estimated_remaining, 2),
        "budget_cap_credits": budget_cap,
        "budget_remaining_credits": budget_remaining,
        "over_budget": (budget_remaining is not None and budget_remaining < 0),
        "shots": rows,
    }


def review(root, job, asr):
    status, r = state(root, job)
    require(status == "received", "Check the take and receipt before QA")
    k = job["id"]
    path = root / "takes" / (k + ".mp4")
    output = root / "qa" / k
    output.mkdir(parents=True, exist_ok=True)
    indices = sorted({round(i * (r["frames"] - 1) / 7) for i in range(8)})
    imgs = qa.frames_from(path, indices)
    thumb_h = 320
    thumb_w = max(80, round(thumb_h * r["width"] / r["height"]))
    contact = Image.new("RGB", (thumb_w * len(indices), thumb_h))
    w, h = min(r["width"], 400), min(r["height"], 244)
    detail = Image.new("RGB", (4 * w, 2 * h))
    for i, img in enumerate(imgs.values()):
        contact.paste(img.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (thumb_w * i, 0))
        x = round((img.width - w) * (0.5 if i % 4 not in (1, 2) else (0.25 if i % 4 == 1 else 0.75)))
        y = round((img.height - h) * (0.28 if i < 4 else 0.54))
        detail.paste(img.crop((x, y, x + w, y + h)), ((i % 4) * w, (i // 4) * h))
    contact.save(output / "contact.jpg", quality=94)
    detail.save(output / "detail-100pct.png")
    for kind in ("film", "performance", "knowledge"):
        sheet = job.get(f"{kind}_review")
        if sheet:
            save(output / f"{kind}-review.json", {
                **sheet, "input_sha256": r["sha256"], "shot": k,
            })
    if asr:
        logs = [output / f"pass1-{engine}-blind.json" for engine in ("sensevoice", "whisper")]
        if not all(p.exists() and read(p)["input_sha256"] == r["sha256"] for p in logs):
            qa.blind_asr((path,), output)
        for p in logs:
            result = read(p)
            require(result["input_sha256"] == r["sha256"] and result["script_or_expected_text_supplied"] is False, p)
            print(p.stem, result["raw_transcript"])
    print(output)


def board(root, jobs, project_url):
    """Local, read-only index. Both the prompts and assets stay local until uploaded."""
    require(re.fullmatch(r"https://flow\.google\.com/(?:project/[0-9a-fA-F-]+)?", project_url),
            "Use the Flow project home URL without query parameters")
    labels = {
        "ready": "待生成",
        "received": "已收片",
        "pending": "待核对提交",
        "verify": "检查素材",
        "changed": "参考有变",
        "rejected": "已弃用待复拍",
    }
    plan_meta = read(root / "plan.json")
    fps = int(plan_meta.get("fps") or 24)
    aspect_ratio = str(plan_meta.get("aspect_ratio") or "9:16")
    css_aspect = aspect_ratio.replace(":", "/")
    budget_cap = plan_meta.get("budget_cap_credits")

    frames = received = 0
    credits = 0.0
    rows = []
    for k, j in jobs.items():
        status, rec = state(root, j)
        first = frames
        frames += sum(e["frames"] for e in j["edits"])
        received += int(status == "received")
        credits += (_receipt_total_credits(rec, k) or 0.0) if rec else 0.0
        takes = _normalize_takes(rec, k) if rec else []
        take_badge = ""
        if takes:
            sel = rec.get("selected_take")
            take_badge = f" · Take {sel if sel is not None else '-'}/{len(takes)}"
        figs = []
        for role, img in j["reference_files"].items():
            if role == "ingredients" and isinstance(img, list):
                for idx, ing in enumerate(img, 1):
                    path = Path(ing["path"])
                    link = escape(path.as_uri())
                    figs.append(f'<a href="{link}"><img src="{link}" alt="素材{idx}"><small>素材{idx} · {escape(path.name)}</small></a>')
                continue
            path = Path(img["path"])
            link = escape(path.as_uri())
            caption = "首帧" if role == "start" else "尾帧"
            figs.append(f'<a href="{link}"><img src="{link}" alt="{caption}"><small>{caption} · {escape(path.name)}</small></a>')
        player = ""
        if status == "received":
            player = f'<video controls preload="metadata" playsinline src="takes/{k}.mp4"></video>'
        lines = "　".join(escape(t) for e in j["edits"] for _, _, t in e.get("subs", []))
        film_review = ""
        if sheet := j.get("film_review"):
            checks = "".join(f"<li>{escape(c)}</li>" for c in sheet["checks"])
            sources = "、".join(escape(s) for s in sheet["sources"])
            film_review = (f"<details><summary>分镜复核</summary><ul>{checks}</ul>"
                           f"<small>知识库来源　{sources}</small></details>")
        rows.append(f"""<article><div class="imgs">{player}{''.join(figs)}</div><section>
<small>{k}　/　{first/fps:05.2f} – {frames/fps:05.2f} 秒　·　计划生成 {j['seconds']} 秒{escape(take_badge)}</small>
<h2>{escape(j['title'])} <span class="{status}">{labels[status]}</span></h2>
<strong>{lines or '无对白'}</strong><p>{escape(j.get('check',''))}</p>{film_review}{kb_workflow.board_section(j.get("knowledge_review"))}
<details><summary>查看提示词</summary><textarea readonly id="p{k}">{escape(j['prompt'])}</textarea>
<button onclick="copyPrompt(this,'p{k}')">复制提示词</button> <a href="prompts/{k}.txt">打开文本</a></details>
</section></article>""")

    title = escape(plan_meta["name"])
    budget_note = f" / 上限 {budget_cap:g} 点" if budget_cap is not None else ""
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + title + """</title><style>
*{box-sizing:border-box}body{margin:0 auto;background:#14191a;color:#f9f3e7;font:16px/1.55 "Microsoft YaHei",sans-serif;max-width:1100px;padding:4vw 5vw}
header{padding:12px 0 28px}h1{font-size:clamp(24px,3vw,38px);line-height:1.3;margin:12px 0}h2{margin:10px 0 18px;line-height:1.4}
a,summary{color:#82e5df;text-decoration:none;cursor:pointer}a:hover,summary:hover{text-decoration:underline}
article{display:grid;grid-template-columns:36% 1fr;gap:30px;padding:26px 0;border-top:1px solid #425052}
.imgs{display:flex;gap:8px;align-items:start;flex-wrap:wrap}.imgs>*{width:calc(50% - 4px);min-width:0}.imgs>*:only-child{width:60%}
img,video{width:100%;border-radius:8px;display:block;aspect-ratio:""" + escape(css_aspect) + """;object-fit:cover;background:#252b2b}
small{display:block;color:#bdcbc9;font-size:13px;letter-spacing:.04em;margin:6px 0}
span{white-space:nowrap;background:#513e28;color:#ffd193;padding:4px 9px;border-radius:4px;font:13px sans-serif;vertical-align:middle}
span.received{background:#234541;color:#8aece0}strong{font-weight:500;color:#ffe0ae}p{color:#c6cecb;font-size:15px}
textarea{display:block;width:100%;height:148px;margin:12px 0;border:1px solid #465657;background:#1b2122;color:#f8faf8;padding:12px;font:14px/1.5 sans-serif}
button{cursor:pointer;background:#8aece0;color:#142425;border:0;padding:8px 18px;border-radius:5px;margin-right:10px}
@media(max-width:680px){article{grid-template-columns:1fr;gap:10px}.imgs>*{max-width:135px}h2{font-size:21px}}
</style><header><a href='""" + project_url + """'>打开 Google Flow ↗</a><h1>""" + title + """</h1>"""
    page += (
        f"<small>{escape(aspect_ratio.replace(':', '∶'))}　/　{fps} fps　/　{frames/fps:g} 秒　·　"
        f"已收片 {received} / {len(jobs)}　·　已登记 {credits:g} 点{escape(budget_note)}</small>"
    )
    page += "<p>点击图片查看参考帧。播放器为下载原片，时间为成片剪辑位置。此页仅供审阅，复制提示词不会提交生成。</p></header>"
    page += "".join(rows) + """<script>async function copyPrompt(b,id){const t=document.getElementById(id);t.focus();t.select();try{await navigator.clipboard.writeText(t.value);b.textContent='已复制'}catch{b.textContent='已选中，按 Ctrl+C'}}</script></html>"""
    save(root / "board.html", page)
    print(root / "board.html")


def _clean_references(root: Path, jobs: dict[str, Any]) -> None:
    """Optionally apply edge-preserving bilateral de-sandpaper pre-clean to reference keyframes."""
    import film_display_prep as fdp

    clean_dir = root / "clean_refs"
    clean_dir.mkdir(parents=True, exist_ok=True)
    cleaned_cache: dict[str, dict[str, str]] = {}

    def clean_one(ref_info: dict[str, str]) -> None:
        src = Path(ref_info["path"])
        key = ref_info["sha256"]
        if key not in cleaned_cache:
            dst = clean_dir / f"{src.stem}_{key[:8]}{src.suffix}"
            if not dst.is_file():
                fdp.clean_keyframe_pre_h3(src, dst, sigma_s=2.0, sigma_r=0.05)
            cleaned_cache[key] = {"cleaned_path": str(dst.resolve()), "cleaned_sha256": qa.file_hash(dst)}
        ref_info.update(cleaned_cache[key])

    for j in jobs.values():
        for role, val in j.get("reference_files", {}).items():
            if role == "ingredients" and isinstance(val, list):
                for item in val:
                    clean_one(item)
            elif isinstance(val, dict):
                clean_one(val)


def _review_compiled_plan(plan, look_bible, client_brief):
    """Check the exact final requests once, with no second round of film/dialogue expansion."""
    reviews = {k: j["knowledge_review"] for k, j in plan["jobs"].items() if j.get("knowledge_review")}
    if not reviews:
        return
    report = commercial_lint.lint_flow_project(plan, look_bible=look_bible, client_brief=client_brief)
    for issue in report["issues"]:
        if issue["severity"] != "ERROR":
            continue
        code = issue["code"]
        target = issue["target_id"].partition(":")[0]  # Subtitle issues carry a :editN suffix.
        if code == "FLOW_BUDGET_CAP_EXCEEDED":
            # Surface this project-wide warning once, including on the local board.
            target = next(iter(reviews))
        if target in reviews:
            message = issue["message"] + " " + issue["suggestion"]
            checks = reviews[target].setdefault("checks", [])
            warning = dict(code=code, status="warn", message=message)
            if warning not in checks:
                checks.append(warning)


def prepare(root, wf, jobs, *, clean_refs: bool = False, look_bible=None, client_brief=None):
    root.mkdir(parents=True, exist_ok=True)
    previous = root / "plan.json"
    previous_plan = read(previous) if previous.exists() else None
    if previous_plan is not None:
        _verify_workflow(wf, previous_plan)
        require(jobs.keys() == previous_plan["jobs"].keys(), "Shot list changed. Use a new --run.")
        # Also protect callers that compiled fresh jobs before passing us an existing run.
        for key, job in jobs.items():
            old = previous_plan["jobs"][key]
            require(_reference_hashes(old["reference_files"]) == _reference_hashes(job["reference_files"]),
                    "Existing references changed. Use a new --run.")
            if "look_bible_hash" in old:
                require(old["look_bible_hash"] == job.get("look_bible_hash"), "Look Bible changed. Use a new --run.")
            path = root / "prompts" / (key + ".txt")
            require(not path.exists() or path.read_text(encoding="utf-8").strip() == old["prompt"],
                    f"Prompt file for {key} changed. Preserve it and use a new --run.")
        jobs.update(previous_plan["jobs"])
    for j in jobs.values():
        require(state(root, j)[0] != "changed", "Existing references changed. Use a new --run.")
    if clean_refs:
        _clean_references(root, jobs)
    ratio = str(wf.get("aspect_ratio") or wf.get("ratio") or "9:16")
    fps = int(wf.get("fps") or 24)
    plan_doc: dict[str, Any] = dict(
        workflow_hash=digest(wf),
        name=wf["name"],
        model=wf.get("model", "Omni 1.2 Flash"),
        aspect_ratio=ratio,
        fps=fps,
        jobs=jobs,
    )
    for opt_key in ("budget_cap_credits", "look_bible", "client_brief", "narrative_profile"):
        if opt_key in wf:
            plan_doc[opt_key] = wf[opt_key]
    if previous_plan is None:
        if look_bible is None and isinstance(wf.get("look_bible"), dict):
            look_bible = wf["look_bible"]
        if client_brief is None and isinstance(wf.get("client_brief"), dict):
            client_brief = wf["client_brief"]
        _review_compiled_plan(plan_doc, look_bible, client_brief)
        save(previous, plan_doc, exclusive=True)
    elif clean_refs:
        save(previous, previous_plan)
    for k, j in jobs.items():
        prompt_file = root / "prompts" / (k + ".txt")
        if previous_plan is None or not prompt_file.exists():
            save(prompt_file, j["prompt"] + "\n")
    path = root / "timeline.json"
    if not path.exists():
        save(
            path,
            plan_timeline(jobs, wf["width"], aspect_ratio=ratio, height=wf.get("height"), fps=fps),
            exclusive=True,
        )


def _print_status(report: dict[str, Any], as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    for row in report["shots"]:
        take_str = f"t{row['active_take'] if row['active_take'] is not None else '-'}/{row['takes_count']}" if row["takes_count"] else "-"
        cost = row["shot_total_credits"]
        if cost is not None:
            cost_str = f"{cost:g}"
        elif row.get("quoted_credits") is not None:
            cost_str = f"~{row['quoted_credits']:g}"
        else:
            cost_str = "-"
        print(f"{row['id']:6}  {row['status']:9}  {row['seconds']}s  {take_str:5}  credits={cost_str:6}  qc={row['qc']:14}  {row['title']}")
    budget_part = ""
    if report["budget_cap_credits"] is not None:
        flag = "OVER BUDGET!" if report["over_budget"] else f"remaining={report['budget_remaining_credits']:g}"
        budget_part = f" | budget_cap={report['budget_cap_credits']:g} ({flag})"
    print(
        f"Shots: {report['shots_received']}/{report['shots_total']} received | "
        f"Takes: {report['takes_total']} | Known receipts: {report['credits_spent']:g} credits"
        f"{budget_part}. Local only, no submission."
    )


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=["prepare", "status", "reserve", "ingest", "select-take", "review", "timeline", "board", "lint"],
    )
    p.add_argument("--project-url", default="https://flow.google.com/")
    p.add_argument("--workflow", type=Path, default=None)
    p.add_argument("--refs", type=Path)
    p.add_argument("--run", type=Path, default=REPO_ROOT / "runtime/ep03-flow01")
    p.add_argument("--shot", help="One shot ID, or comma-separated IDs for timeline")
    p.add_argument("--source", type=Path)
    p.add_argument("--credits", type=float, help="Displayed quote for reserve, actual receipt for ingest")
    p.add_argument("--note", default="")
    p.add_argument("--take-note", default="", help="Per-take director/QA note recorded in take ledger")
    p.add_argument("--reject-reason", default="", help="Mark ingested or previous take as rejected with reason")
    p.add_argument("--take", type=int, help="1-based take number for select-take")
    p.add_argument("--retake", action="store_true", help="Allow reserving a retake for an already-received shot")
    p.add_argument("--clean-refs", action="store_true", help="Bilateral pre-clean reference keyframes on prepare")
    p.add_argument("--no-knowledge", action="store_true",
                   help="Prepare a fresh run without automatic knowledge directions, including per-shot overrides")
    p.add_argument("--asr", action="store_true")
    p.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON for status")
    p.add_argument("--timeline", type=Path, help="Optional timeline.json for lint")
    p.add_argument("--look-bible", type=Path, help="Optional look_bible.json for prepare/lint")
    p.add_argument("--brief", type=Path, help="Optional client_brief.json for prepare/lint")
    p.add_argument("--profile", choices=tuple(commercial_lint.PROFILES.keys()), default=None)
    p.add_argument("--json-out", type=Path, help="Write lint JSON report to path")
    p.add_argument("--md-out", type=Path, help="Write lint Markdown report to path")
    args = p.parse_args(argv)

    root = args.run.resolve()
    require(args.credits is None or (math.isfinite(args.credits) and args.credits >= 0), "Invalid credits")

    if args.action == "lint":
        wf_path = args.workflow
        tl_path = args.timeline
        spent_credits = None
        if wf_path is None and (root / "plan.json").is_file():
            wf_path = root / "plan.json"
            plan_obj = read(wf_path)
            spent_credits = build_status_report(root, plan_obj)["credits_spent"]
            if tl_path is None and (root / "timeline.json").is_file():
                tl_path = root / "timeline.json"
        if wf_path is None:
            wf_path = REPO_ROOT / "workflows/google_flow_omni_ep03.json"
        wf_obj = read(wf_path.resolve(strict=True))
        tl_obj = read(tl_path.resolve(strict=True)) if tl_path else None
        lb_obj = read(args.look_bible.resolve(strict=True)) if args.look_bible else _load_optional_json(wf_obj.get("look_bible"), wf_path.resolve().parent)
        br_obj = read(args.brief.resolve(strict=True)) if args.brief else _load_optional_json(wf_obj.get("client_brief"), wf_path.resolve().parent)
        report = commercial_lint.lint_flow_project(
            wf_obj,
            timeline=tl_obj,
            look_bible=lb_obj,
            client_brief=br_obj,
            profile=args.profile,
            spent_credits=spent_credits,
        )
        if args.json_out:
            save(args.json_out.resolve(), report)
        if args.md_out:
            save(args.md_out.resolve(), commercial_lint.format_markdown(report))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            sys.exit(1)
        return

    if args.action == "prepare":
        wf_path = args.workflow or (REPO_ROOT / "workflows/google_flow_omni_ep03.json")
        wf = read(wf_path)
        lb_obj = read(args.look_bible.resolve(strict=True)) if args.look_bible else _load_optional_json(wf.get("look_bible"), wf_path.resolve().parent)
        prior = root / "plan.json"
        refs = args.refs or (resolve_repo_path(wf["references"]) if wf.get("references") else wf_path.resolve().parent)
        jobs = compile_plan(wf, refs, look_bible=lb_obj,
                            no_knowledge=args.no_knowledge, previous_plan=read(prior) if prior.exists() else None)
        brief = None
        if not prior.exists() and any(j.get("knowledge_review") for j in jobs.values()):
            brief = read(args.brief.resolve(strict=True)) if args.brief else _load_optional_json(
                wf.get("client_brief"), wf_path.resolve().parent
            )
        prepare(root, wf, jobs, clean_refs=args.clean_refs, look_bible=lb_obj, client_brief=brief)
        plan_doc = read(root / "plan.json")
        for key, job in plan_doc["jobs"].items():
            for check in job.get("knowledge_review", {}).get("checks", []):
                if check["status"] in ("warn", "warning", "fail", "error"):
                    print(f"[Flow {key}] {check['code']} {check['message']}", file=sys.stderr)
    else:
        plan_doc = read(root / "plan.json")
        jobs = plan_doc["jobs"]

    if args.action in ("prepare", "status"):
        _print_status(build_status_report(root, plan_doc), as_json=args.as_json)
    elif args.action == "board":
        board(root, jobs, args.project_url)
    elif args.action == "timeline":
        keys = (args.shot or ",".join(jobs)).split(",")
        require(all(k in jobs and state(root, jobs[k])[0] == "received" for k in keys), "Missing or unverified take")
        path = root / ("preview-" + "-".join(keys) + ".json")
        tl_width = min(read(root / "timeline.json")["width"], *(state(root, jobs[k])[1]["width"] for k in keys))
        ratio = plan_doc.get("aspect_ratio", "9:16")
        fps = int(plan_doc.get("fps") or 24)
        timeline = plan_timeline(jobs, tl_width, keys, aspect_ratio=ratio, fps=fps)
        require(not path.exists() or read(path) == timeline, "Existing timeline has edits. Preserve it.")
        if not path.exists():
            save(path, timeline, exclusive=True)
        print(path)
    else:
        require(args.shot in jobs, "Set --shot to a valid ID")
        job = jobs[args.shot]
        if args.action == "reserve":
            for role, ref in job["reference_files"].items():
                if role == "ingredients" and isinstance(ref, list):
                    for item in ref:
                        require(qa.file_hash(Path(item["path"])) == item["sha256"], "Ingredient changed after preparation")
                else:
                    require(qa.file_hash(Path(ref["path"])) == ref["sha256"], "Reference changed after preparation")
            require(
                (root / "prompts" / (job["id"] + ".txt")).read_text(encoding="utf-8").strip() == job["prompt"],
                "Prompt changed after preparation",
            )
            claim(root, job, args.credits, retake=args.retake, note=args.note)
            print("Reserved locally. No browser request made.")
        elif args.action == "ingest":
            require(args.source, "Specify --source")
            rec = ingest(
                root,
                job,
                args.source.resolve(strict=True),
                args.credits,
                args.note,
                take_note=args.take_note,
                reject_reason=args.reject_reason,
            )
            print(json.dumps(rec, ensure_ascii=False))
        elif args.action == "select-take":
            require(args.take is not None and args.take >= 1, "Specify --take with a positive 1-based integer")
            rec = select_take(root, job, args.take, reject_reason=args.reject_reason)
            print(json.dumps(rec, ensure_ascii=False))
        else:
            review(root, job, args.asr)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, StopIteration, RuntimeError) as exc:
        sys.exit(f"Flow Omni: {exc}")
