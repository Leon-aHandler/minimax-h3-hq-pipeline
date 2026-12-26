"""Link a hook plan to a local take and optionally file a V2 technical or human review."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_loader import REPO_ROOT
from film_kb.ingest import check_card
from film_kb.neural import HOME
import qa_media as qa


def read(path):
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError(f"需要 JSON 对象：{path.name}")
    return doc


def probe(media):
    # Count actual decoded frames. Restrict the demuxer to ordinary local footage.
    result = qa.run(qa.FFPROBE, "-v", "error", "-threads", 2, "-protocol_whitelist", "file",
                    "-format_whitelist", "mov,matroska,avi,mpegts", "-count_frames",
                    "-show_streams", "-show_format", "-of", "json", media)
    if result.stderr.strip():
        raise ValueError("解码发现错误，请先检查素材")
    data = json.loads(result.stdout)
    streams = [s for s in data["streams"] if not s.get("disposition", {}).get("attached_pic")]
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if not video or int(video.get("nb_read_frames", 0)) < 2:
        raise ValueError("没有可解码的视频轨")
    duration = float(video.get("duration", data["format"].get("duration", 0)))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("无法核验视频时长")
    audio_start = audio_duration = 0.0
    if audio and int(audio.get("nb_read_frames", 0)) > 0:
        audio_start = float(audio.get("start_time", 0)) - float(video.get("start_time", 0))
        audio_duration = float(audio.get("duration", duration))
        if not math.isfinite(audio_start) or not math.isfinite(audio_duration) or audio_duration <= 0:
            raise ValueError("无法核验音轨时长")
    return dict(seconds=duration, frames=int(video["nb_read_frames"]), video=video["codec_name"],
                audio=audio["codec_name"] if audio_duration else None, audio_start=audio_start,
                audio_seconds=audio_duration)


def _check_prompt(prompt, hooks):
    if any(not cue.get("direction") or cue["direction"] not in prompt for cue in hooks["cues"]):
        raise ValueError("钩子方向与生成记录的模型输入不符")


def h3_receipt(root, hooks):
    # Without a saved generation graph the caller can only compare, not certify a take.
    graph = root / "workflow-api.json"
    result = read(root / "result.json") if (root / "result.json").is_file() else {}
    if not graph.is_file():
        return []
    nodes = read(graph)
    prompt = nodes.get("5", nodes.get("31", {})).get("inputs", {}).get("prompt")
    if not prompt:
        return []
    _check_prompt(prompt, hooks)
    if "sha256" in result:
        from h3_checkpoint import digest
        if not result.get("workflow_sha256"):
            return []
        if digest(nodes) != result["workflow_sha256"]:
            raise ValueError("分阶段 H3 输出与工作流签名不一致")
        return [result["sha256"]]
    # Reuse OutputReceipt's path key without opening files named by the JSON.
    if (root / "exports.json").is_file():
        result = read(root / "exports.json")
        if "28" not in result:
            return []
        names = [result[k]["copy"] for k in ("14", "28") if k in result]
        final_index = len(names) - 1
    elif result.get("out"):
        names = [result["out"], result.get("pass1_out")]
        final_index = 0
    else:
        return []
    key = hashlib.sha256(json.dumps([os.path.normcase(p) for p in names if p]).encode()).hexdigest()
    path = root.parent / "generation-receipts" / (key + ".json")
    if not path.is_file():
        return []
    receipt = read(path)
    if not receipt.get("result") or not all(result.get(k) == v for k, v in receipt["result"].items()):
        raise ValueError("H3 成片记录与回执不一致")
    if not receipt.get("knowledge"):
        return []
    if receipt["knowledge"]["prompt"] != prompt or len(receipt["files"]) != len(list(filter(None, names))):
        raise ValueError("H3 提示词或输出清单与回执不一致")
    return [receipt["files"][final_index]]


def flow_receipt(root, job, shot, fps):
    import flow_omni as flow

    receipt = root / "receipts" / f"{shot}.json"
    if not receipt.is_file():
        return []
    rec = read(receipt)
    if not job.get("fingerprint") or rec["fingerprint"] != job["fingerprint"]:
        raise ValueError("Flow 镜头指纹不匹配")
    keys = ("model", "ratio", "seconds", "outputs", "prompt")
    if not all(k in job for k in (*keys, "reference_files", "id")):
        return []
    spec = {k: job[k] for k in keys}
    if fps != 24:
        spec["fps"] = fps
    if job["id"] != shot or flow.digest([spec, flow._reference_hashes(job["reference_files"])]) != rec["fingerprint"]:
        raise ValueError("Flow 实际提示词或参考图指纹不匹配")
    _check_prompt(job["prompt"], job["knowledge_review"]["hooks"])
    state, current = flow.state(root, job)
    if state != "received" or current != rec:
        raise ValueError("Flow 活动原片不完整、已拒收、等待重拍或回执已变化")
    if "takes" in rec and not any(t.get("take_number") == rec.get("selected_take")
                                  and t.get("status") == "active" and t.get("sha256") == rec.get("sha256")
                                  for t in rec["takes"]):
        raise ValueError("Flow 当前选版和活动回执不一致")
    return [rec["sha256"]]


def post_receipt(plan):
    root = plan.parent.parent if plan.parent.name.casefold() == "qc" else plan.parent
    summary = root / "delivery.json"
    if not summary.is_file():
        return [], None
    delivery = read(summary)
    if not delivery.get("drama_hooks") or not delivery.get("edit_ir"):
        return [], None
    if (root / delivery["drama_hooks"]).resolve() != plan:
        raise ValueError("钩子报告不属于本次交付")
    ir_path = (root / delivery["edit_ir"]).resolve()
    if ir_path.parent != root or not ir_path.is_file():
        return [], None
    # Each aspect ratio has its own report. Never mix a sibling variant into this take.
    return [delivery["master_sha256"]], read(ir_path)


def select(plan, shot):
    doc = read(plan)
    root = plan.parent
    hashes, ir = [], None
    if "jobs" in doc:
        if not shot or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", shot) or shot not in doc["jobs"]:
            raise ValueError("Flow 需要 --shot 指定计划内的镜号")
        job = doc["jobs"][shot]
        engine = "flow"
        hooks = job["knowledge_review"]["hooks"]
        hashes = flow_receipt(root, job, shot, doc.get("fps", 24))
    elif shot is not None:
        raise ValueError("--shot 仅用于 Flow 分镜计划")
    elif "cues" in doc:
        hooks, engine = doc, "post"
        hashes, ir = post_receipt(plan)
    else:
        sheet = doc.get("preflight", doc)["knowledge_review"]
        engine = sheet["engine"]
        if engine != "h3":
            raise ValueError("请选择 H3 预检、Flow 计划或后期钩子报告")
        hooks = sheet["hooks"]
        if not doc.get("dry_run"):
            hashes = h3_receipt(root, hooks)
    if hooks.get("enabled") is not True or hooks.get("version") != 1 or not hooks.get("cues"):
        raise ValueError("所选镜头没有可复核的钩子")
    return engine, hooks, hashes, ir


def check_clip(cue, ir, hooks):
    """Undo the edit IR's half-transition trims, then check the actual master interval."""
    from post_edit import XFADE_TRANSITION_MAP

    clips = ir["clips"]
    fps = ir["fps"]
    idx = cue["clip_index"]
    if type(idx) is not int or idx < 0 or fps != hooks.get("fps") or fps <= 0:
        raise ValueError("后期镜号或帧率不匹配")
    pos = idx + int(hooks.get("title_frames", 0) > 0)
    if pos >= len(clips) or clips[pos]["id"] != cue["clip_id"]:
        raise ValueError("后期钩子镜号不匹配")

    def overlap(index):
        tr = clips[index]["transition_in"] if index < len(clips) else {}
        return tr["frames"] if tr.get("type") in XFADE_TRANSITION_MAP else 0

    head = overlap(pos) - overlap(pos) // 2
    offset = (clips[pos]["timeline_in_frames"] - head) / fps
    duration = (clips[pos]["timeline_duration_frames"] + head + overlap(pos + 1) // 2) / fps
    if not 0 <= cue["start"] < cue["end"] <= duration + .001:
        raise ValueError("局部时间窗超出剪辑范围")
    start, end = offset + cue["start"], offset + cue["end"]
    if cue["kind"] == "lead":
        frames = cue["lead_frames"]
        if not idx or type(frames) is not int or not 2 <= frames <= 6:
            raise ValueError("无效的声音先行帧数")
        start, end = offset - frames / fps, offset
    if not all(math.isclose(cue[key], value, abs_tol=.001) for key, value in (
            ("clip_offset_s", offset), ("timeline_start_s", start), ("timeline_end_s", end))):
        raise ValueError("钩子时间窗与成片剪辑位置不匹配")


def windows(hooks, media, post, ir=None):
    cues = hooks["cues"]
    if not isinstance(cues, list) or (post and len(hooks.get("results", [])) != len(cues)):
        raise ValueError("后期需使用含实际执行时间的 QC/drama-hooks.json")
    rows = []
    for i, cue in enumerate(hooks["results"] if post else cues):
        ref = cue["ref"]
        if not isinstance(ref, str) or not re.fullmatch(r"DH-[A-Z0-9-]+", ref):
            raise ValueError("无效的钩子编号")
        row = dict(ref=ref)
        if post:
            if any(cue[k] != cues[i][k] for k in ("ref", "clip_index", "kind", "start", "end")):
                raise ValueError("后期执行结果与计划不符")
            row.update({k: cue[k] for k in ("kind", "clip_index", "status", "reason", "measured_db", "stem",
                                             "lead_frames", "clip_id") if k in cue})
            if cue["status"] == "skipped":
                rows.append(row)
                continue
            if cue["status"] != "applied":
                raise ValueError("未知后期操作状态")
            if ir is not None:
                check_clip(cue, ir, hooks)
            a, b = cue["timeline_start_s"], cue["timeline_end_s"]
            audible = cue["kind"] != "hold"
        else:
            row.update(channel=cue["channel"], direction=cue.get("direction", ""))
            if cue.get("pairing"):
                row["pairing"] = cue["pairing"]
            a, b = cue["start"], cue["end"]
            audible = cue["channel"] in ("audio", "music")
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (a, b)) or not 0 <= a < b <= media["seconds"] + .001:
            raise ValueError(f"{ref} 时间窗超出视频范围")
        if audible and (not media["audio"] or a + .05 < media["audio_start"]
                        or b > media["audio_start"] + media["audio_seconds"] + .05):
            raise ValueError(f"{ref} 缺少覆盖时间窗的音轨")
        rows.append(dict(row, start=a, end=b))
    return rows


def review(plan, media, *, shot=None, rating="pending", note="", at=None):
    if rating not in ("good", "bad", "pending"):
        raise ValueError("未知评价")
    note = note.strip()
    if len(note) > 500 or (rating != "pending" and (not note or at is None)):
        raise ValueError("人工评价须指定 --at 与 --note，最多 500 字")
    plan, media = plan.resolve(strict=True), media.resolve(strict=True)
    plan_hash, media_hash = qa.file_hash(plan), qa.file_hash(media)
    engine, hooks, hashes, ir = select(plan, shot)
    if hashes and media_hash not in hashes:
        raise ValueError("媒体 SHA-256 与该镜头的回执不匹配")
    info = probe(media)
    if ir is not None and info["frames"] != ir["total_frames"]:
        raise ValueError("实际帧数与交付工程不一致")
    rows = windows(hooks, info, engine == "post", ir)
    if at is not None and (type(at) not in (float, int) or not 0 <= at < info["seconds"]):
        raise ValueError("观察时间不在成片范围内")
    if qa.file_hash(plan) != plan_hash or qa.file_hash(media) != media_hash:
        raise ValueError("复核中原文件发生变化")
    if select(plan, shot) != (engine, hooks, hashes, ir):
        raise ValueError("复核中选版或回执发生变化")
    confirmed = bool(hashes)
    refs = list(dict.fromkeys(ref for r in rows for ref in (r["ref"], r.get("pairing")) if ref))
    observed = [r["ref"] for r in rows if "start" in r and at is not None and r["start"] <= at < r["end"]]
    assessed = confirmed and rating != "pending" and bool(observed)
    label = {"good": "人工认可", "bad": "人工指出问题", "pending": "待人工评价"}[rating]
    binding = "回执哈希一致" if confirmed else "仅作对照，未核验生成来源"
    timing = "" if at is None else f"第 {at:g} 秒。"
    source = " ".join(filter(None, (engine, shot)))
    summary = f"{source} 钩子复核。{binding}。{label}。{timing}{note}"
    fields = [plan_hash, media_hash, shot, confirmed, rating, note, at]
    token = hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()[:32]
    return check_card(dict(
        id="hook-review-" + token, title=f"钩子复核 · {engine} · {shot or media.stem} · {label}",
        text=f"{summary} 时长 {info['seconds']:.3f} 秒，{info['frames']} 帧。涉及 {'、'.join(refs[:16])}。",
        level="K2" if assessed else "K0", version="1",
        status="failed" if rating == "bad" else "active" if assessed else "draft",
        stage="post" if engine == "post" else "production", engine=engine if engine != "post" else "any",
        tags=["钩子复核", label, *refs], related=refs,
        evidence=[f"{plan.name} SHA256 {plan_hash}", f"{media.name} SHA256 {media_hash}"],
        verification=f"ffprobe 解码帧计数、音视频轨、时间窗。{binding}。",
        film=dict(module="validation", source=engine, shot=shot, rating=rating, note=note, at=at,
                  receipt_matched=confirmed, media=info, cues=rows, observed_refs=observed,
                  role=hooks.get("role"), snapshot=hooks.get("snapshot"),
                  checked_utc=datetime.now(timezone.utc).isoformat())
    ))


def save(card):
    if not re.fullmatch(r"hook-review-[0-9a-f]{32}", card["id"]):
        raise ValueError("非法复核编号")
    home = Path(os.getenv("FILM_KB_HOME") or HOME).resolve()
    cards = (home / "cards").resolve()
    if cards.parent != home or cards.is_relative_to(REPO_ROOT / "knowledge"):
        raise ValueError("只允许写入独立本地知识库")
    cards.mkdir(parents=True, exist_ok=True)
    target = cards / (card["id"] + ".json")
    # Publish complete JSON atomically. The link operation cannot replace an existing card.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=cards, suffix=".tmp", delete=False) as pending:
            tmp = Path(pending.name)
            payload = {"schema": "film-kb/v2", "cards": [card]}
            pending.write((json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())
        os.link(tmp, target)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="本地短剧钩子实片复核，默认只读")
    parser.add_argument("--plan", type=Path, required=True, help="H3 preflight.json、Flow plan.json 或 QC/drama-hooks.json")
    parser.add_argument("--media", type=Path, required=True, help="实际视频文件")
    parser.add_argument("--shot", help="Flow 分镜号")
    parser.add_argument("--at", type=float, help="人工观察时间，成片起点起算的秒数")
    parser.add_argument("--note", default="", help="观察到的问题、有效做法或复拍方向")
    parser.add_argument("--rating", choices=("good", "bad", "pending"), default="pending")
    parser.add_argument("--save", action="store_true", help="写入本地经验卡，拒绝覆盖")
    opts = vars(parser.parse_args(argv))
    write = opts.pop("save")
    try:
        card = review(**opts)
        path = save(card) if write else None
        print(json.dumps(dict(card=card, path=str(path) if path else None), ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
