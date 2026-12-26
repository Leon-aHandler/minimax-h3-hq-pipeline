"""Local reviews and bounded creative direction for H3 and Google Flow."""

from __future__ import annotations

from html import escape
import json
import os
import re

import knowledge_creation as creation
import drama_hooks


# Checks are stable, authored questions. Retrieved text is evidence, never executable.
CHECKS = {
    "story": "人物想得到什么？哪个选择改变了局面，结尾如何回应它？",
    "opening": "开场能否用观众看得见的动作或冲突提出问题，少靠旁白解释？",
    "directing": "动作、站位和视线是否让观众看清谁在影响谁？",
    "camera": "景别、机位和运镜是否保留了关键表情与道具，接镜有没有越轴？",
    "acting": "重音和停顿是否由对方的反应触发，原词与句尾是否完整？",
    "production": "本机或云端的模型、画幅、帧数与生成约束是否符合当前镜头？",
    "post": "接镜、声画同步、字幕和对白完整性是否经过原片对照？",
    "market": "题材和平台数据是否标明观察日期、指标含义和来源？",
    "any": "证据是否直接回答问题，适用条件与当前镜头是否相同？",
}
TOPICS = {
    "story": "编剧 人物动机 故事结构 选择与反转",
    "opening": "商业短剧 开场设计 第一镜 抓住观众",
    "directing": "导演 场面调度 动作 站位 视线",
    "camera": "电影摄影 镜头语言 景别 构图 接镜",
    "acting": "生活化对白 表演 重音 停顿 接话",
    "production": "生成前检查 镜头 提示词 工作流",
    "post": "剪辑 声音 字幕 同步 质检 验收",
    "market": "商业短剧 平台 题材 热度 榜单",
    "any": "",
}
LEVELS = {
    "K0": "来源线索",
    "K1": "创作参考",
    "K2": "待试拍",
    "K3": "本机已验证",
    "K4": "原场景获认可",
    "K5": "多项目已验证",
}
HEADER = re.compile(r"(?im)^[ \t]*@knowledge\b([^\r\n]*)(?:\r?\n|$)")


class LocalGraph(dict):
    """Keep a private request outside the serializable ComfyUI graph and checkpoint hashes."""


def h3_request(text):
    headers = list(HEADER.finditer(text))
    if not headers:
        return text, None
    if len(headers) != 1 or headers[0].start() != 0:
        raise ValueError("Place one @knowledge directive before @film and @performance")
    raw = headers[0].group(1).strip()
    config = json.loads(raw) if raw.startswith(("{", "[", '"')) or raw in ("true", "false") else raw or True
    if isinstance(config, dict) and set(config) == {"hooks"}:
        drama_hooks.options(config["hooks"])
    elif config is not False:
        _settings(
            config, ["production"], "create"
        )  # Also validate in the H3 linter without opening the index.
    return text[headers[0].end() :], config


def _database():
    from film_kb import KnowledgeBase
    from film_kb.store import DEFAULT_LIBRARY, HOME, ROOT

    # The first lookup checks source changes. Avoid re-scanning the corpus for each shot.
    if not os.getenv("FILM_KB_LIBRARY") and not DEFAULT_LIBRARY.is_dir():
        # Fresh clone: do not prune the user's index just because the separate notes are offline.
        from pathlib import Path
        return KnowledgeBase(library=ROOT / "knowledge",
                             home=Path(os.getenv("FILM_KB_HOME") or HOME) / "bundled", auto_refresh=False)
    return KnowledgeBase(auto_refresh=False)


def _settings(value, auto_stages, default_purpose):
    if value is True:
        value = {}
    if isinstance(value, str):
        value = {"query": value}
    if not isinstance(value, dict) or set(value) - {
        "query",
        "stage",
        "stages",
        "purpose",
        "limit",
        "min_level",
    }:
        raise ValueError("knowledge expects true, false, a question, or a review object with known fields")
    query = value.get("query")
    if "query" in value and (not isinstance(query, str) or not query.strip() or len(query) > 500):
        raise ValueError("knowledge.query must be a nonempty question of up to 500 characters")
    if "stage" in value and "stages" in value:
        raise ValueError("Use knowledge.stage or knowledge.stages, not both")
    stages = value.get("stages", ["any"] if query else auto_stages)
    if "stage" in value:
        stages = [value["stage"]]
    if (
        not isinstance(stages, list)
        or not 1 <= len(stages) <= len(CHECKS)
        or any(not isinstance(s, str) or s not in CHECKS for s in stages)
        or len(set(stages)) != len(stages)
    ):
        raise ValueError("Invalid knowledge stages. Use distinct entries from " + ", ".join(CHECKS))
    purpose = value.get("purpose", default_purpose)
    if purpose not in ("research", "create", "execute", "diagnose"):
        raise ValueError("Unknown knowledge.purpose")
    limit = value.get("limit", 3 if default_purpose == "diagnose" else 2)
    minimum = value.get("min_level", 0 if purpose == "research" else 1)
    if type(limit) is not int or not 1 <= limit <= 5 or type(minimum) is not int or not 0 <= minimum <= 5:
        raise ValueError("knowledge.limit must be 1..5 and min_level 0..5")
    return query, stages, purpose, limit, minimum


def _context(shot, stage):
    """Only short descriptive fields, never paths, reference assets or release configuration."""
    if stage == "production" and shot.get("production_context"):
        return shot["production_context"]
    film = shot.get("film_review") or {}
    fields = {
        "story": ("structure", "beat"),
        "opening": ("opening",),
        "directing": ("staging",),
        "camera": ("camera",),
        "market": ("benchmark",),
    }
    if film and stage in fields:
        from film_school import FIELDS, library

        # Ask about the actual selected card, not the first few checks from a different stage.
        names = fields[stage]
        selected = [
            f"{FIELDS[name]}.{film[name]} " + library()[FIELDS[name]][film[name]]["label"]
            for name in names
            if name in film
        ]
        if selected:
            return " ".join(selected)
    performance = shot.get("performance_review") or {}
    if performance and stage == "acting":
        return (
            "profiles."
            + str(performance.get("profile", ""))
            + " "
            + " ".join(str(performance.get(k, "")) for k in ("label", "focus"))
        )[:240]
    notes = [shot.get("title", ""), shot.get("check", "")]
    prompt = str(shot.get("prompt", "")).split("overall_soundscape:")[0]
    scene = re.sub(r"integrated_multimodal_description:|<[^>]*>|\[.*?\]", "", prompt)
    return " ".join(" ".join(str(t) for t in [*notes, scene] if t).split())[:240]


def _automatic(shot):
    stages = []
    if film := shot.get("film_review"):
        stages.append("story")
        if film.get("opening"):
            stages.append("opening")
        stages.extend(("directing", "camera"))
        if film.get("benchmark"):
            stages.append("market")
    if shot.get("performance_review") or shot.get("has_dialogue") or "<d>" in shot.get("prompt", ""):
        stages.append("acting")
    stages.append("production")
    return stages


class Adviser:
    """One search client per compilation, with reuse across identical shot questions."""

    def __init__(self):
        self.kb = None
        self.cache = {}
        self.snapshot = None

    def review(self, value, engine, shot, *, post=False, choices=None):
        if value is False or value is None:
            return None
        query, stages, purpose, limit, minimum = _settings(
            value, ["post"] if post else _automatic(shot), "diagnose" if post else "create"
        )
        if self.kb is None:
            self.kb = _database()
        items = []
        for stage in stages:
            topic = "" if stage == "production" and shot.get("production_context") else TOPICS[stage]
            if choices and stage in choices:
                topic = " ".join([*choices[stage], topic])
            question = query or (topic + " " + _context(shot, stage)).strip()
            key = (engine, stage, purpose, limit, minimum, question)
            if key not in self.cache:
                data = self.kb.search(
                    question, engine=engine, stage=stage, purpose=purpose, limit=limit, min_level=minimum
                )
                if self.snapshot is not None and self.snapshot != data.get("snapshot"):
                    raise ValueError("知识库在工作流编译期间已更新，请重新预检。")
                self.snapshot = data.get("snapshot")
                refs = []
                if not data["abstained"]:
                    for hit in data["hits"][:limit]:
                        ref = {
                            k: hit[k] for k in ("id", "source", "line", "title", "level", "status", "score")
                        }
                        ref["use"] = (
                            LEVELS.get(hit["level"], "待核验")
                            if hit["status"] == "active"
                            else "仅供对照，请核实状态"
                        )
                        for key_name in ("revision", "ref", "version"):
                            if hit.get(key_name):
                                ref[key_name] = hit[key_name]
                        ref["excerpt"] = hit["text"][:360]
                        refs.append(ref)
                self.cache[key] = dict(
                    stage=stage,
                    query=question,
                    check=CHECKS[stage],
                    mode=data["mode"],
                    snapshot=data.get("snapshot"),
                    abstained=not refs,
                    evidence=refs,
                )
            items.append(self.cache[key])
        return dict(
            version=1, engine=engine, purpose=purpose, min_level=minimum, local_only=True, items=items
        )

    def create(self, request, engine, shot):
        """Resolve once before hashing. An explicit question is still a read-only review."""
        if request is False or request is None:
            return shot["prompt"], None
        config = shot.get("hooks", True)
        if isinstance(request, dict) and set(request) == {"hooks"}:
            config = request["hooks"]
            request = True
        if request is not True:
            sheet = self.review(request, engine, shot)
            return creation.apply(shot, engine, sheet, None), sheet
        choices = creation.targets(shot, engine)
        stages = _automatic(shot)
        if not shot.get("film_review"):
            stages = list(dict.fromkeys([*choices, "directing", "camera", *stages]))
        sheet = self.review(dict(stages=stages), engine, shot, choices=choices)
        if (not shot.get("film_review") and shot.get("film") is not False and not (choices.keys() - {"acting"})
                and not creation.matches(creation.scene_text(shot["prompt"]), creation.MULTI)):
            focus = self.review({"stage": "production", "query": creation.FOCUS_QUERY}, engine, shot)
            sheet["items"].extend(focus["items"])
        prompt = creation.apply(shot, engine, sheet, choices)
        return drama_hooks.apply(self, shot, engine, prompt, sheet, config), sheet


def _h3_shot(nodes):
    node = nodes["5"]
    first, second = node["inputs"], nodes["22"]["inputs"]
    route = (
        "首尾帧 FL2VA"
        if "last_frame" in first
        else "首帧 I2VA"
        if "first_frame" in first
        else "文生视频 T2VA"
    )
    if node["class_type"] == "MiniMaxH3ReferenceToVideo":
        route = "多图参考 Ref2VA"
    if "63" in nodes and nodes["63"]["class_type"] == "MiniMaxH3FunControlNetApply":
        route = "ControlNet 控制视频"
    context = (
        f"H3 {route}，一采 {first['width']}×{first['height']}、{first['length']} 帧，"
        f"如何复现 {second['width']}×{second['height']} 的原生音画二采参数？"
    )
    return dict(node.get("_meta", {}), prompt=first["prompt"], production_context=context,
                seconds=first["length"] / 24)


def h3_create(nodes):
    return Adviser().create(getattr(nodes, "knowledge_request", None), "h3", _h3_shot(nodes))


def h3_review(nodes):
    return Adviser().review(getattr(nodes, "knowledge_request", None), "h3", _h3_shot(nodes))


def _flow_shot(job):
    context = (
        f"Google Flow {job['model']}，{job['ratio']} {job['seconds']} 秒，"
        "生成前怎样用 prepare、lint 核对分镜和预算？"
    )
    return dict(job, production_context=context)


def flow_create(adviser, request, job):
    return adviser.create(request, "flow", _flow_shot(job))


def flow_review(adviser, request, job):
    return adviser.review(request, "flow", _flow_shot(job))


def post_review(edl):
    """Accept a prepared edit or a raw V2 manifest. Do not decode media twice."""
    value = edl.pop("knowledge", None)
    if value is False or value is None:
        return None
    clips = edl.get("clips") or edl.get("shots") or edl.get("timeline") or []
    engines = set()
    for clip in clips:
        h3 = "clips" not in edl or any(key in clip for key in ("run", "checkpoint", "file", "shot_id"))
        default = edl.get("engine", "h3" if h3 else "flow")
        origin = clip.get("origin", {})
        engines.add(origin.get("engine", clip.get("engine", default)))
        override = clip.get("video_override")
        if isinstance(override, dict) and "engine" in override:
            engines.add(override["engine"])
    engine = next(iter(engines)) if len(engines) == 1 else "any"
    features = [
        "混剪" if len(engines) > 1 else "",
        "字幕" if any(c.get("subs") for c in clips) else "",
        "转场" if any(c.get("transition_in") for c in clips) else "",
    ]
    shot = dict(title=edl.get("name"), prompt=" ".join(features))
    sheet = Adviser().review(value, engine, shot, post=True)
    print(json.dumps({"knowledge_review": sheet}, ensure_ascii=False, indent=2))
    return sheet


def save_post_review(sheet, out_dir):
    if sheet:
        with (out_dir / "QC" / "knowledge-review.json").open("x", encoding="utf-8") as report:
            json.dump(sheet, report, ensure_ascii=False, indent=2)


def board_section(review):
    if not review:
        return ""
    parts = [
        "<details><summary>本地知识复核</summary><small>以下证据为制订计划时保存的版本，复用前请核对当前状态。</small>"
    ]
    hooks = review.get("hooks") or {}
    if hooks.get("enabled"):
        parts.append(f"<p>短剧钩子 · {escape(hooks['role'])}</p>")
        for cue in hooks["cues"]:
            parts.append(f"<p>{cue['start']:g}–{cue['end']:g} 秒 · {escape(cue['channel'])} "
                         f"· {escape(cue['ref'])} · {escape(cue['direction'])}</p>")
        for check in hooks["checks"]:
            parts.append(f"<small>{escape(check['message'])}</small>")
    for change in review.get("applied", []):
        parts.append(f"<p>已应用 {escape(change['ref'])} · {escape(change['direction'])}</p>")
    for check in review.get("checks", []):
        parts.append(f"<p>{escape(check['code'])} · {escape(check['message'])}</p>")
    for item in review["items"]:
        parts.append(f"<p>{escape(item['check'])}</p>")
        if item["abstained"]:
            parts.append("<small>没有足够依据，请人工确认。</small>")
        for ref in item["evidence"]:
            parts.append(
                f"<small>{escape(ref['level'])} · {escape(ref['use'])} · {escape(ref['status'])} · "
                f"{escape(ref['source'])} #{int(ref['line'])}</small>"
                f"<p>{escape(ref['excerpt'])}</p>"
            )
    return "".join(parts) + "</details>"
