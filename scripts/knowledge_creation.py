"""Translate applicable local evidence into bounded, non-spoken shot directions."""
from __future__ import annotations

from functools import lru_cache
import re

import dialogue_direction as dialogue
import film_school


def spoken(prompt, engine):
    if engine == "h3":
        return dialogue.H3_LINE.findall(prompt)
    return [a or b for a, b in dialogue.FLOW_LINE.findall(prompt)]


def scene_text(prompt):
    # An actor saying "zoom in" or "open the door" is not a camera or blocking cue.
    scene = prompt.partition(dialogue.HEADERS[1])[0]
    scene = dialogue.H3_LINE.sub("", dialogue.FLOW_LINE.sub("", scene))
    return re.sub(r"\[Shot \d+\]|integrated_multimodal_description:", "", scene, flags=re.I).strip()


def matches(scene, pattern):
    return bool(re.search(pattern, scene, re.I))


STATIC = r"\b(?:locked(?:[- ]off)?|static|fixed|stationary)\s+(?:camera|frame|shot|tripod)|固定机位|固定镜头|锁死机位"
MOVE = r"\b(?:dolly|push|pull|zoom|truck|crane)[ -](?:in|back|out|up|forward)|推近|拉远|推镜|升降镜头"
NEGATIVE = r"\b(?:no|without|avoid|never|do not)\s+(?:any\s+)?(?:camera\s+)?(?:dolly|zoom|push|pull|motion|move|pan|rack)|不要推|禁止推|不推|不拉"
OPEN = r"开场|开篇|首镜|第一镜|opening (?:shot|scene)|cold open"
MULTI = r"\b(?:montage|cut to|jump cut|time[- ]lapse|split screen)\b|蒙太奇|切到|转场|分屏|跳切|延时摄影"


# Negative framing constraints can contain the exact names of directions to avoid.
_VISUAL = (r"手指|手掌|手部|双手|手入镜|特写|过肩|全景|中景|推镜|推近|拉远|视点|主观|目光|视线|调度|转焦|同清|"
           r"\b(?:hands?|fingers?|close[- ]?up|insert shot|over[- ]the[- ]shoulder|ots|wide shot|"
           r"medium shot|deep focus|pov|rack focus|eye contact|push in|dolly|zoom)\b")
_FORBID = r"不(?:要|可|能|许|得|使用|出现|拍|露|入镜)|禁止|避免|勿|拒绝|不可见|\b(?:no|not|never|avoid|without|exclude|hidden|out of frame)\b"
_DENIED = re.compile(
    rf"(?:{_FORBID})[^,，。；;.!?\n]{{0,20}}(?:{_VISUAL})|"
    rf"(?:{_VISUAL})\s*(?:必须|绝对|are |is |stay |must be )?(?:{_FORBID})", re.I)


def restricted_visual(scene):
    return bool(_DENIED.search(scene))


def performance_text(prompt):
    # Soundscape directions about timing and overlap matter, but quoted lines do not.
    text = prompt.partition(dialogue.HEADERS[2])[0]
    return dialogue.H3_LINE.sub("", dialogue.FLOW_LINE.sub("", text))


def targets(shot, engine):
    """Narrow retrieval to compatible V2 choices. Existing cards own their respective fields."""
    prompt = shot["prompt"]
    scene = scene_text(prompt)
    words = spoken(prompt, engine)
    performance = performance_text(prompt)
    result = {}
    if (not shot.get("film_review") and shot.get("film") is not False
            and not restricted_visual(scene) and not matches(scene, MULTI)):
        # Use visible action cues, never infer a new character, prop or camera move.
        if matches(scene, OPEN) and matches(scene, r"受阻|拦住|阻止|挡住|interrupt|blocks? |stops? .*from"):
            result["opening"] = ["openings.friction"]
        if matches(scene, r"做出选择|下定决心|决定了|makes? (?:a|the) (?:choice|decision)|chooses? "):
            result["story"] = ["beats.choose"]
        elif matches(scene, r"发现线索|读出线索|reveals? (?:a|the) clue|finds? (?:a|the) clue"):
            result["story"] = ["beats.clue"]
        hand = matches(scene, r"手指|指尖|双手|[左右]手|递给|接过|按下|拾起|拿起|放下|伸手|手掌|手里|"
                              r"\b(?:hands?|fingers?|fingertips?|picks? up|reaches? for|grasps?|passes? the|presses?)\b")
        gaze = matches(scene, r"看向|目光|视线|对视|抬眼|注视|转头|glances? |gaze|looks? (?:up|at|toward)|eye contact")
        hidden = matches(scene, r"不露手|不见手|手在画外|手部不可见|no hands?|without (?:any )?hands?|hands? (?:hidden|out of)")
        blocking = []
        if hand and not hidden and not matches(scene, r"仅拍脸|脸部特写|face[- ]only|extreme close[- ]up of .*face"):
            blocking.append("staging.prop")
        if gaze and not matches(scene, r"只拍手|只见手|hands? only|不露脸|背对镜头|eyes? closed"):
            blocking.append("staging.listen")
        if matches(scene, r"前景.+[后背]景|foreground.+background"):
            blocking.append("staging.depth")
        if blocking:
            result["directing"] = blocking
        if not matches(scene, MOVE + "|" + NEGATIVE + r"|不要特写|拒绝特写|no close|handheld|手持|跟拍|跟移"):
            if matches(scene, r"过肩镜头|over[- ]the[- ]shoulder"):
                result["camera"] = ["camera.ots"]
            elif matches(scene, r"细节插镜|物件特写|道具特写|手部特写|insert shot|macro (?:shot|detail)"):
                result["camera"] = ["camera.insert"]
            elif matches(scene, r"主观视角|第一人称视角|point[- ]of[- ]view|\bpov\b"):
                result["camera"] = ["camera.pov"]
            elif matches(scene, r"前后同清|deep focus"):
                result["camera"] = ["camera.deep"]
            elif matches(scene, r"听者近景|听者特写|close[- ]up of the listener") and not words:
                result["camera"] = ["camera.reaction"]
    if (words and shot.get("has_dialogue") is not False and not shot.get("performance_review")
            and shot.get("performance") is not False
            and not matches(performance, r"旁白|画外音|独白|朗诵|唱歌|歌唱|播音|配音|voice[- ]?over|narrat|singing|monologue")):
        if len(words) > 1:
            if not matches(performance, r"异口同声|齐声|同时说|同时发声|重叠|抢话|unison|simultaneously|overlap|speak together"):
                result["acting"] = ["rules.response"]
        elif matches(performance, r"调侃|强颜欢笑|玩笑掩饰|wry|jokes? to hide"):
            result["acting"] = ["profiles.wry"]
        elif matches(performance, r"压着火|克制怒|忍住怒|抑制怒|restrained anger|holding back anger"):
            result["acting"] = ["profiles.pressure"]
        elif matches(performance, r"怒吼|咆哮|喊叫|哭喊|急促|大声|shout|scream|yell|frantic|urgent|rapid|angry|怒"):
            result["acting"] = ["rules.action"]
        else:
            result["acting"] = ["profiles.natural"]
    return result


@lru_cache(maxsize=2)
def _revisions(source, data):
    from film_kb.ingest import read_source

    return {c["ref"]: (c["id"], c["revision"]) for c in read_source(source, data)}


def direction(hit, allowed):
    """Resolve ONLY a reviewed catalog field, never a search excerpt or an arbitrary local card."""
    ref = hit.get("ref")
    if (ref not in allowed or hit["status"] != "active" or hit["level"] < "K2"):
        return None
    section, key = ref.split(".")
    catalog = dialogue if section in ("profiles", "rules") else film_school
    source = "knowledge/" + catalog.LIBRARY.name
    if hit["source"] != source:
        return None
    data = catalog.LIBRARY.read_bytes()
    if _revisions(source, data).get(ref) != (hit["id"], hit.get("revision")):
        return None
    value = catalog._library(data)[section][key]["direction"]
    if not isinstance(value, str) or not (0 < len(value) <= 160) or film_school.UNSAFE.search(value):
        return None
    return value

# The note establishes one action per shot. The only transferable wording here is authored locally.
FOCUS_QUERY = "每镜写一个动作 选调度和景别 影视制作V2 工作流与试拍"
FOCUS_DIRECTION = "Keep the primary visual beat clear, without introducing a competing action."


def focus_evidence(hit):
    return (hit["source"] == "00-影视制作V2/05-工作流与试拍.md"
            and hit["level"] >= "K2" and hit["status"] == "active"
            and "每镜写一个动作" in hit["excerpt"])


def precheck(shot, engine, sheet):
    """Run before dispatch. Warnings remain local, user constraints are never silently weakened."""
    prompt = shot["prompt"]
    scene = scene_text(prompt)
    lines = spoken(prompt, engine)
    checks = []
    def record(code, message, status="warn"):
        checks.append(dict(code=code, status=status, message=message))

    if restricted_visual(scene):
        record("KB_EXPLICIT_LIMIT", "镜头含明确的排除要求，保留原文，仅提供检索依据。", "info")
    if matches(scene, STATIC) and matches(re.sub(NEGATIVE, "", scene, flags=re.I), MOVE):
        record("KB_CAMERA_CONFLICT", "同镜同时要求固定机位和移动镜头，请确认优先项。")
    if matches(scene, MULTI) and matches(scene, r"一镜到底|连续长镜头|one (?:continuous )?take|no cuts?|continuous shot"):
        record("KB_EDIT_CONFLICT", "连续镜头和切镜要求同时出现，请确认是否拆镜。")
    if engine == "h3" and (prompt.count("<d>") != len(lines) or prompt.count("</d>") != len(lines)):
        record("KB_DIALOGUE_TAGS", "对白标签不成对或缺少语言标记，请核对原句。")
    if lines and (shot.get("has_dialogue") is False or matches(performance_text(prompt), r"没有对白|无对白|禁止说话|no (?:speech|dialogue)")):
        record("KB_SILENT_CONFLICT", "无对白要求与台词标记并存，请确认是否为画面文字。")
    if shot.get("has_dialogue") and not lines:
        record("KB_DIALOGUE_UNMARKED", "该镜声明了对白，未识别到成对的原句标记，请确认台词。")
    if lines:
        # Conservative planning hint only. No retiming, trimming or fabricated ASR.
        chars = sum(len(re.findall(r"[\u3400-\u9fff]|[A-Za-z0-9]+", line)) for line in lines)
        seconds = shot.get("seconds")
        if seconds and chars > 5 * seconds:
            record("KB_SPEECH_LOAD", f"{seconds:g} 秒约需说 {chars} 个汉字或单词，建议试读并检查尾字，必要时拆镜。")
    missing = [row["stage"] for row in sheet["items"] if row["abstained"]]
    if missing:
        record("KB_MISSING", "以下阶段缺少适用依据，保留原要求：" + "、".join(dict.fromkeys(missing)))
    return checks


def apply(shot, engine, sheet, choices):
    """Append up to three compatible directions, entirely outside dialogue and H3 audio."""
    prompt = shot["prompt"]
    checks = precheck(shot, engine, sheet)
    applied = []
    sheet.update(checks=checks, applied=applied)
    if choices is None:  # An explicit research query or an old review object.
        sheet["mode"] = "review"
        return prompt
    sheet["mode"] = "create"
    if engine == "h3":
        positions = [prompt.find(header) for header in dialogue.HEADERS]
        if (any(prompt.count(tag) != 1 for tag in dialogue.HEADERS) or positions != sorted(positions)
                or not scene_text(prompt)):
            checks.append(dict(code="KB_SECTIONS", status="warn", message="三段式描述不完整，仅复核。"))
            return prompt
    if any(c["code"] != "KB_MISSING" and c["status"] in ("warn", "info") for c in checks):
        return prompt
    for row in sheet["items"]:
        stage = row["stage"]
        if len(applied) == 3:
            break
        for hit in row["evidence"]:
            if row["query"] == FOCUS_QUERY and focus_evidence(hit):
                hint, ref = FOCUS_DIRECTION, "single-beat"
            else:
                hint, ref = direction(hit, choices.get(stage, [])), hit.get("ref")
            if not hint or hint in prompt or any(item["direction"] == hint for item in applied):
                continue
            applied.append(dict(stage=stage, ref=ref, direction=hint, id=hit["id"], source=hit["source"],
                                revision=hit["revision"], level=hit["level"]))
            break
    if not applied:
        return prompt
    hints = " ".join(a["direction"] for a in applied)
    if engine == "h3":
        before, tag, after = prompt.partition(dialogue.HEADERS[1])
        out = before.rstrip() + " " + hints + before[len(before.rstrip()):] + tag + after
        if out.partition(tag)[2] != after:
            raise ValueError("Knowledge application changed H3 audio")
    else:
        out = prompt.rstrip() + " " + hints
    if spoken(out, engine) != spoken(prompt, engine):
        raise ValueError("Knowledge application changed the dialogue")
    checks.append(dict(code="KB_PRESERVED", status="ok", message="已核对原词与新增指令，未改动对白。"))
    return out
