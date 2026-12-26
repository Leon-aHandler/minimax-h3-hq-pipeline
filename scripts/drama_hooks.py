"""Local short-drama hook planning. Only fixed production language may enter native prompts."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re

import knowledge_creation as creation

SOURCE = "knowledge/cards/drama-hooks.json"
CATALOG = Path(__file__).resolve().parents[1] / SOURCE
ROLES = ("auto", "opening", "middle", "ending", "bridge")


@lru_cache(maxsize=1)
def _trusted(data):
    from film_kb.ingest import read_source

    return {c["id"]: c["revision"] for c in read_source(SOURCE, data)}


class Library:
    """One eligible set per compilation, intersecting index decisions and checked-in revisions."""

    def __init__(self, kb, expected=None):
        self.kb = kb
        self.cards = {}
        self.snapshot = expected
        if not hasattr(kb, "hook_candidates") or not CATALOG.is_file():
            return
        self.snapshot, rows = kb.hook_candidates()
        if expected and expected != self.snapshot:
            raise ValueError("知识库版本已变化，请重新编译分镜。")
        trusted = _trusted(CATALOG.read_bytes())
        for row in rows:
            if (row["source"] == SOURCE and row["status"] == "active" and row["level"] >= "K2"
                    and row["engine"] == "any" and trusted.get(row["id"]) == row.get("revision")):
                self.cards[row["id"]] = row
        self.cache = {}

    def choose(self, keys, context):
        choices = list(dict.fromkeys(k for k in keys if k in self.cards))
        if not choices:
            return None
        if len(choices) == 1:
            return choices[0]
        # Only compatible, locally checked IDs are candidates. The scene ranks them.
        clean = re.sub(r"[A-Za-z0-9_-]+[.-][A-Za-z0-9_.-]+", " ", context)
        query = "短剧钩子 " + " ".join(choices) + " " + " ".join(clean.split())[:200]
        if query not in self.cache:
            result = self.kb.search(query, limit=min(len(choices), 20), min_level=2, purpose="create")
            if self.snapshot != result["snapshot"]:
                raise ValueError("钩子检索期间索引已更新，请重新编译。")
            self.cache[query] = next((h["id"] for h in result["hits"]
                                      if h["id"] in choices and h["source"] == SOURCE
                                      and h["revision"] == self.cards[h["id"]]["revision"]), None)
        return self.cache[query]

    def evidence(self, ids):
        return [dict(module=c["film"]["module"], **{field: c[field] for field in
                ("id", "version", "revision", "source", "line", "title", "level", "status")})
                for c in (self.cards[k] for k in dict.fromkeys(ids) if k in self.cards)]


def _check(code, message, status="info"):
    return dict(code=code, message=message, status=status)


def _range(start, end, seconds):
    return round(max(0., min(seconds, start)), 4), round(max(0., min(seconds, end)), 4)


def plan_post(edl):
    """Produce only relative, bounded edit decisions. Post checks actual stems before execution."""
    base = dict(version=1, enabled=False, cues=[], checks=[], evidence=[])
    clips = edl.get("clips") or []
    if (not clips or edl.get("hooks") is False or edl.get("knowledge") is False
            or all(c.get("hooks") is False or c.get("knowledge") is False for c in clips)):
        return base
    from kb_workflow import _database
    library = Library(_database())
    if not library.cards:
        base["checks"].append(_check("HOOK_UNAVAILABLE", "没有可用的钩子卡，保留原始剪辑。"))
        return base
    post = edl.get("post") or {}
    bgm = post.get("bgm")
    has_music = bool(bgm.get("src") or bgm.get("path")) if isinstance(bgm, dict) else bool(bgm)
    refs = ["DH-VERIFY-POST", "DH-FAIL-DENSITY", "DH-FAIL-SPEECH", "DH-FAIL-SYNC"]
    fps = edl.get("fps", 24)
    playhead = 0.
    last_accent = -10.
    for i, clip in enumerate(clips):
        seconds = clip["frames"] / fps
        if clip.get("transition_in"):
            from post_edit import _parse_transition_in, XFADE_TRANSITION_MAP
            transition = _parse_transition_in(clip["transition_in"], i)
            if transition["type"] in XFADE_TRANSITION_MAP:
                playhead -= transition["frames"] / fps
        start_time = playhead
        playhead += seconds
        config = clip.get("hooks", True)
        if config is False or clip.get("knowledge") is False:
            continue
        config = config if isinstance(config, dict) else {}
        offset = float(clip.get("in", 0)) if config.get("source_time") else 0.
        span = float(clip.get("out", offset + seconds)) - offset if config.get("source_time") else seconds
        windows_in = {}
        for item in config.get("cues", []):
            if not isinstance(item, dict) or not isinstance(item.get("ref"), str) or item["ref"] not in library.cards:
                continue
            a, b = item.get("start", offset), item.get("end", offset + span)
            if not all(type(x) in (int, float) and math.isfinite(x) for x in (a,b)) or span <= 0:
                continue
            left, right = _range((a-offset)*seconds/span, (b-offset)*seconds/span, seconds)
            if left < right:
                windows_in[item["ref"]] = (left, right)
        refs_in = windows_in.keys()
        refs.extend(sorted(refs_in))
        role = config.get("role", "opening" if not i else "ending" if i == len(clips)-1 else "middle")
        no_audio = clip.get("mute") or clip.get("mute_native_audio") or any(
            isinstance(s, dict) and (s.get("audio_allowed") is False or s.get("audio") is False)
            for s in (config, edl.get("hooks")))
        if role == "bridge" or seconds < .32:
            continue

        def cue(kind, ref, start, end, db=0.):
            if ref not in library.cards:
                return
            a, b = _range(start, end, seconds)
            if b - a >= .12:
                base["cues"].append(dict(clip_index=i, kind=kind, start=a, end=b, db=db, ref=ref))
                refs.append(ref)

        subs = clip.get("subs") or []
        speech = bool(subs or clip.get("has_dialogue") or clip.get("dialogue"))
        if no_audio:
            base["checks"].append(_check("HOOK_SOUND_LOCK", f"第 {i+1} 段保留原声音轨。"))
        elif speech:
            # Captions are timed on the untrimmed source. Map the first audible one onto the edit.
            start = float(clip.get("in", 0.))
            span = float(clip.get("out", start + seconds)) - start
            windows = [_range((float(s[0]) - start) * seconds / span,
                              (float(s[1]) - start) * seconds / span, seconds)
                       for s in subs if isinstance(s, (list, tuple)) and len(s) >= 2 and span > 0]
            windows = [(a, b) for a, b in windows if b > a]
            if not subs or windows:
                a, b = min(windows) if windows else (0., min(2.5, seconds))
                cue("focus", "DH-FAIL-SPEECH", a - .08, b + .08, -2.5)
                if has_music:
                    cue("dip", "DH-MUSIC-DIP", a - .12, b + .12, -4.)
        elif start_time - last_accent >= 3.:
            accents = [v for k,v in windows_in.items() if k in {
                "DH-DETAIL", "DH-QUIET", "DH-IMPACT", "DH-CLUE", "DH-BREATH", "DH-OBSTACLE",
                "DH-SYNC", "DH-SPACE", "DH-DEADLINE", "DH-OFFSCREEN", "DH-MOTIF", "DH-CONTRAST"}]
            if "DH-LEAD" in refs_in and i and windows_in["DH-LEAD"][0] <= 1/fps:
                cue("lead", "DH-LEAD", 0., .2)
            elif accents or (role == "opening" and "cues" not in config):
                a, b = min(accents) if accents else (.16, min(1.07, seconds * .55))
                cue("focus", "DH-QUIET", a-.08, min(b+.08, a+1.4), -2.)
                if has_music:
                    cue("dip", "DH-MUSIC-DIP", a-.12, min(b+.12, a+1.5), -3.)
            if base["cues"] and base["cues"][-1]["clip_index"] == i:
                last_accent = start_time
        else:
            base["checks"].append(_check("HOOK_DENSITY", f"第 {i+1} 段靠近前一重音，不再叠加。"))
        if role == "ending" or "DH-PAYOFF" in refs_in or "DH-END" in refs_in:
            cue("hold", "DH-ENDING", seconds - .55, seconds)
            if has_music and not speech and not no_audio:
                cue("return", "DH-MUSIC-RETURN", seconds - 1.2, seconds, -3.)
    base.update(enabled=True, snapshot=library.snapshot, evidence=library.evidence(refs))
    return base


# No quote, title, source text or generated control tag is ever copied from a hit.
# Each mapping is a constrained realization of the corresponding approved card.
DIRECTIONS = {
    "DH-FIRST3": "Make the first meaningful detail legible within the first three seconds.",
    "DH-FIRST5": "Give the opening action time to register before its consequence.",
    "DH-CLUE": "Let the revealing detail register before the reaction, without explaining its meaning.",
    "DH-OBSTACLE": "Show the point of interruption first and hold the interrupted motion briefly.",
    "DH-DEADLINE": "Keep the existing sign of time pressure visible as the choice is made.",
    "DH-MIDDLE": "Let the change in the action redirect attention once, then settle.",
    "DH-PAYOFF": "Let the visible consequence answer the earlier question before the shot ends.",
    "DH-END": "Hold the last unresolved reaction without adding an explanation.",
    "DH-IDENTITY": "Let the identifying word land before the listener reacts.",
    "DH-RELATION": "Leave a beat after the relationship is disclosed.",
    "DH-QUESTION": "Let the question hang briefly before the response.",
    "DH-WARNING": "Keep the warning close and intelligible, with a short pause after it.",
    "DH-TIMER": "Give the spoken time limit one clear stress.",
    "DH-UNFINISHED": "Let the trailing breath mark the unfinished line. Do not complete it.",
    "DH-ORDER": "Deliver the instruction once and leave the next beat unanswered.",
    "DH-HURT": "Underplay the hurt and leave a small silence after the line.",
    "DH-PARADOX": "Give the contradictory word a light emphasis, then pause.",
    "DH-DETAIL": "Let one existing contact sound stand out at the instant of contact.",
    "DH-OFFSCREEN": "Keep the specified sound off screen until its source is revealed.",
    "DH-BREATH": "Keep the specified breath audible in the gap, clear of the words.",
    "DH-IMPACT": "Use one brief onset for the specified impact and let it decay naturally.",
    "DH-QUIET": "Let the room tone recede briefly at the turning point without cutting off words.",
    "DH-MOTIF": "Keep the recurring sound recognizable at the same distance.",
    "DH-SPACE": "Preserve the indicated distance and approach of the sound source.",
    "DH-ASYMMETRY": "Let the audience hear the cue before the character notices it.",
    "DH-LEAD": "Let the existing sound lead its visual reveal by a brief beat.",
    "DH-SYNC": "Keep the visible action and the specified sound on the same beat.",
    "DH-CONTRAST": "Preserve the contrast between the existing sound and the visible reaction.",
}


def options(value):
    if type(value) is bool:
        return {"role": "auto"} if value else None
    if not isinstance(value, dict) or value.keys() - {"role", "seconds", "audio", "visual", "story"}:
        raise ValueError("hooks expects true, false or a role/channel object")
    if value.get("role", "auto") not in ROLES:
        raise ValueError("Unknown hooks.role")
    if "seconds" in value and (type(value["seconds"]) not in (int, float)
                               or not 0 < value["seconds"] <= 3600):
        raise ValueError("hooks.seconds must be between 0 and 3600")
    if any(type(value[k]) is not bool for k in ("audio", "visual", "story") if k in value):
        raise ValueError("hooks channel switches must be true or false")
    return {"role": "auto", **value}


def _dialogue(lines):
    if not lines:
        return []
    line = lines[0].strip()
    for pattern, key in (
        (r"(?:…|\.{3}|——)[。！？!?]?$", "UNFINISHED"),
        (r"别回头|小心|快跑|危险|别动|来不及|watch out|look out", "WARNING"),
        (r"只剩|还有.{0,6}(?:秒|分钟)|最后.{0,4}秒|seconds left", "TIMER"),
        (r"亲生|不是[你我他她]的?(?:爸|妈|父亲|母亲|哥哥|姐姐|妹妹|弟弟|孩子|女儿|儿子)", "RELATION"),
        (r"董事长|原来你是|真实身份|你究竟是谁", "IDENTITY"),
        (r"明明已经|早就死|怎么可能|不可能", "PARADOX"),
        (r"不要开门|不许|立刻|不准|马上离开|don't open", "ORDER"),
        (r"从没爱过|再也不想|不爱你|恨你", "HURT"),
        (r"[？?]|吗[。!！]?$", "QUESTION"),
    ):
        if re.search(pattern, line, re.I):
            return ["DH-" + key]
    return []


# Physical sounds must be requested or motivated by the action in the shot.
SOUNDS = (
    ("ASYMMETRY", r"观众先听|只有观众|旁人没有听|audience hears"),
    ("MOTIF", r"又响|再度响|再次响|重复响|repeated (?:sound|knock)|rings? again"),
    ("SPACE", r"由远及近|渐行渐远|越来越近|approaching footsteps|sound recedes"),
    ("OFFSCREEN", r"画外(?!音旁白)|门外.{0,9}(?:声|响)|远处.{0,7}(?:响|鸣笛)|off[- ]?screen (?:sound|noise|knock|voice)"),
    ("IMPACT", r"玻璃碎|急刹|摔门|巨响|猛地关|door slams|glass shatters"),
    ("BREATH", r"倒吸|喘息|喘气|呼吸声|吞咽|gasps?|audible breath"),
    ("QUIET", r"骤静|突然安静|环境声.{0,5}(?:变弱|消失)|falls quiet"),
    ("DETAIL", r"咔哒|滴答|叮当|敲门|钥匙.{0,4}(?:落地|碰撞)|拍在|拍击声|铃声|按下按钮|clicks?|soft tap|paper rustle|ticking|key[s]? (?:fall|tapp)|knocking"),
)
SILENCE = r"静音|完全无声|全程无声|无音效|不要音效|不加音效|绝对安静|无声音|无任何声音|silent (?:film|track)|no (?:audio|sound|sfx)|mute all|complete silence"
NEGATION = r"禁止|严禁|不要|避免|不许|不得|不可|勿|不能|不加|不配|没有|无|别|without\b|avoid\b|\bno\b|\bnever\b|\bnot\b"
SOUND_NOUN = r"音效|声音|脚步|敲门|拟音|呼吸|喘|铃声|咔哒|停顿|旁白|声效|sound|effect|knock|breath|pause|noise"


def _denied(text, pattern):
    # Limit scope to the current clause; "No music. The key clicks." retains the key.
    return bool(re.search(rf"(?:{NEGATION})[^，、。！？,;.!?\n]{{0,16}}(?:{pattern})", text, re.I))


def _signals(shot, engine):
    prompt = shot["prompt"]
    film = shot.get("film_review") or {}
    action = str(film.get("action") or creation.scene_text(prompt))
    # H3 node titles are technical labels, e.g. "no input images", never scene constraints.
    scene = action if film or engine == "h3" else str(shot.get("title", "")) + "。 " + action
    audio = creation.performance_text(prompt)
    lines = creation.spoken(prompt, engine)
    beat, opening = film.get("beat"), film.get("opening")
    candidates = []
    if opening == "timer" or re.search(r"倒计时|末班|最后.{0,4}秒|时间将尽|countdown|deadline", scene, re.I):
        candidates.append("DH-DEADLINE")
    if opening == "friction" or beat == "block" or re.search(
            r"拦住|阻止|打断|挡住|突然按住|夺走|抢走|interrupt|blocks? |stops? .*from", scene, re.I):
        candidates.append("DH-OBSTACLE")
    if opening in ("alarm", "secret", "after", "dispute", "protect") or beat in ("clue", "turn", "counter") or re.search(
            r"线索|异常|不对劲|露出|渗血|血迹|空位|裂痕|藏着|clue|stain|out of place|reveals? ", scene, re.I):
        candidates.append("DH-CLUE")
    if beat == "payoff" or re.search(r"兑现|揭晓|回收伏笔|真相大白|payoff", scene, re.I):
        candidates = ["DH-PAYOFF"]
    if re.search(r"结尾悬念|戛然而止|悬而未决|未揭晓|cliffhanger", scene, re.I):
        candidates = ["DH-END"]
    physical = ["DH-" + key for key, pattern in SOUNDS if re.search(pattern, audio, re.I)]
    speech = _dialogue(lines) if (shot.get("has_dialogue") is not False and shot.get("performance") is not False
                                 and not re.search(r"不停顿|不间断|齐声|同时说|重叠|抢话|overlap|unison|no pause|voice[- ]?over|旁白", audio, re.I)) else []
    silent = (shot.get("mute") or shot.get("mute_native_audio") or shot.get("audio") is False or
              re.search(SILENCE, audio, re.I) or _denied(audio, SOUND_NOUN)
              or any(_denied(audio, pattern) for _,pattern in SOUNDS))
    visual_lock = _denied(audio, r"揭晓|剧透|结尾悬念|钩子|倒计时|拦住|打断|线索|露出|特写|伏笔|cliffhanger|countdown|reveal|hook")
    return dict(scene=scene, audio=audio, beat=beat, opening=opening, visual=candidates,
                physical=physical, speech=speech, silent=bool(silent), visual_lock=visual_lock, lines=lines)


def _role(scene, config, shot):
    if config["role"] != "auto":
        return config["role"]
    if scene["opening"] or re.search(r"开场|片头|第一镜|首镜|cold open|opening shot", scene["scene"], re.I):
        return "opening"
    if scene["beat"] in ("payoff", "echo") or "DH-END" in scene["visual"]:
        return "ending"
    if scene["beat"]:
        return "middle"
    if shot.get("_hook_count", 1) > 1:
        if shot["_hook_index"] == 0:
            return "opening"
        return "ending" if shot["_hook_index"] == shot["_hook_count"] - 1 else "middle"
    return "opening"


def _pairing(data, audio):
    if re.search(r"声画反差|情绪反差|声音与画面相反|counterpoint|contrasts? with", data["audio"], re.I):
        return "DH-CONTRAST"
    if audio in ("DH-OFFSCREEN", "DH-ASYMMETRY") or data["opening"] == "sound":
        return "DH-LEAD"
    if audio in ("DH-DETAIL", "DH-IMPACT"):
        return "DH-SYNC"
    return None


def design(library, shot, engine, config=True, *, blocked=False):
    """One dramatic question per beat, with aligned evidence, local timing and no invented dialogue."""
    setting = options(config)
    plan = dict(version=1, enabled=False, role="bridge", cues=[], checks=[], evidence=[])
    if setting is None:
        return plan
    seconds = min(shot["seconds"], setting.get("seconds", shot["seconds"]))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid shot duration for hook planning")
    data = _signals(shot, engine)
    role = _role(data, setting, shot)
    refs = ["DH-TAXONOMY", "DH-FAIL-DENSITY", "DH-FAIL-SPOILER", "DH-FAIL-EMOTION",
            {"h3": "DH-VERIFY-H3", "flow": "DH-VERIFY-FLOW"}.get(engine, "DH-VERIFY-POST")]
    plan.update(enabled=True, role=role, seconds=round(seconds, 4), snapshot=library.snapshot,
                audio_allowed=not data["silent"] and setting.get("audio", True))
    if not library.cards:
        plan["enabled"] = False
        plan["checks"].append(_check("HOOK_UNAVAILABLE", "缺少有效的钩子卡，仅保留原有方向。"))
        return plan
    if (blocked or data["visual_lock"] or role == "bridge" or seconds < .45 or shot.get("film") is False
            or creation.restricted_visual(data["scene"])):
        plan.update(enabled=False, audio_allowed=False)
        plan["checks"].append(_check("HOOK_REST", "本镜有明确限制、时长过短或承担过渡，保留原文。"))
        plan["evidence"] = library.evidence(refs)
        return plan
    timing = {"opening": "DH-FIRST3", "middle": "DH-MIDDLE", "ending": "DH-ENDING"}[role]
    refs.append(timing)
    if role == "opening" and seconds > 3:
        refs.append("DH-FIRST5")
    if timing not in library.cards:
        plan.update(enabled=False, audio_allowed=False)
        plan["checks"].append(_check("HOOK_TIMING", "缺少适用的时间规则，未添加钩子。"))
        plan["evidence"] = library.evidence(refs)
        return plan

    def emit(channel, key, start, end):
        if not key or key not in library.cards or not setting.get(channel, True):
            return
        a, b = _range(start, end, seconds)
        if b <= a:
            return
        refs.append(key)
        plan["cues"].append(dict(channel=channel, ref=key, start=a, end=b, direction=DIRECTIONS[key]))

    visual = library.choose(data["visual"], data["scene"])
    explicit_open = data["opening"] or re.search(r"第一镜|首镜|开场|开篇|opening shot", data["scene"], re.I)
    if not visual and role == "opening" and explicit_open and not data["visual"]:
        visual = "DH-FIRST3" if seconds >= 3 else "DH-FIRST5"
    if role == "ending" and not visual and data["beat"] in ("payoff", "echo"):
        visual = "DH-PAYOFF"
    if role == "middle" and not visual and data["beat"] in ("turn", "choose", "admit", "revise"):
        visual = "DH-MIDDLE"
    context = data["audio"]
    if re.search(r"先揭晓|开场揭晓|直接公布答案|reveal the answer immediately", context, re.I):
        plan["checks"].append(_check("HOOK_SPOILER", "已明确要求先揭晓，不额外制造延迟揭晓。"))
        visual = None
    cap = min(seconds, 3.) if role == "opening" else seconds
    beat = (max(0., seconds - 1.4) if role == "ending" else
            min(.3, cap * .12) if role == "opening" else seconds * .32)
    if visual:
        if visual in ("DH-PAYOFF", "DH-END", "DH-MIDDLE"):
            emit("story", visual, beat, min(cap, beat + 1.5))
        else:
            emit("visual", visual, beat, min(cap, beat + 1.45))
            if visual == "DH-OBSTACLE" and role == "opening" and seconds >= 3:
                emit("story", "DH-FIRST5", 1.8, min(5., seconds))
    if data["lines"]:
        refs.append("DH-FAIL-SPEECH")
    if data["silent"] or not setting.get("audio", True):
        plan["checks"].append(_check("HOOK_SOUND_LOCK", "按原有声音限制跳过听觉方向。"))
    else:
        # Speech is always prioritized over incidental sounds. One audible accent at most.
        sound = library.choose(data["speech"], " ".join(data["lines"]))
        if not sound:
            sound = library.choose(data["physical"], context)
        if sound:
            pairing = _pairing(data, sound)
            if pairing:
                refs.extend([pairing, "DH-FAIL-SYNC"])
            if len(data["physical"]) + len(data["speech"]) > 1:
                plan["checks"].append(_check("HOOK_DENSITY", "多个听觉候选只选择一处，优先保证对白。"))
            if pairing == "DH-LEAD" and beat > .1 and pairing in library.cards:
                start, end = max(0., beat - .2), beat
            elif sound in data["speech"]:
                start, end = 0., min(seconds, 5.)
            else:
                start, end = beat, min(cap, beat + .65)
            emit("audio", sound, start, end)
            if pairing and pairing in library.cards and plan["cues"] and plan["cues"][-1]["ref"] == sound:
                cue = plan["cues"][-1]
                cue["pairing"] = pairing
                cue["direction"] += " " + DIRECTIONS[pairing]
    if not plan["cues"]:
        plan["checks"].append(_check("HOOK_REST", "本镜无需新增悬念或声音重音。"))
    plan["evidence"] = library.evidence(refs)
    return plan


def apply(adviser, shot, engine, prompt, sheet, config):
    """Finalize the actual model text before the Flow hash or either H3 conditioning pass."""
    if config is False:
        sheet["hooks"] = dict(version=1, enabled=False, role="bridge", cues=[], checks=[], evidence=[])
        return prompt
    if not hasattr(adviser, "hook_library"):
        adviser.hook_library = Library(adviser.kb, adviser.snapshot)
    blocked = any(c["code"] not in ("KB_MISSING", "KB_PRESERVED") for c in sheet["checks"])
    plan = design(adviser.hook_library, shot, engine, config, blocked=blocked)
    sheet["hooks"] = plan
    if not plan["cues"]:
        return prompt
    # Retain the authored sections verbatim. H3 consumes both visual and non-spoken sound cues
    # in its integrated multimodal description, without changing the original soundtrack fields.
    from dialogue_direction import HEADERS
    head, boundary, tail = prompt.partition(HEADERS[1]) if engine == "h3" else (prompt, "", "")
    additions = []
    for cue in plan["cues"]:
        if cue["direction"] in head:
            continue
        if cue["direction"] in shot["prompt"]:
            continue
        additions.append(cue["direction"])
    if not additions:
        return prompt
    text = head.rstrip() + " " + " ".join(additions) + head[len(head.rstrip()):] + boundary + tail
    if creation.spoken(text, engine) != creation.spoken(prompt, engine):
        raise ValueError("Hook direction changed spoken lines")
    return text


def carry(plan, in_s=0., out_s=None, duration=None):
    """Minimal timeline handoff. Never pass KB contents, user prompts or private review notes."""
    if not plan or not plan.get("enabled"):
        return False
    start = float(in_s)
    end = float(out_s) if out_s is not None else float(plan["seconds"])
    scale = float(duration) / (end-start) if duration is not None and end > start else 1.
    cues = []
    for c in plan["cues"]:
        a, b = max(start, c["start"]), min(end, c["end"])
        if b > a:
            for key in (c["ref"], c.get("pairing")):
                if key:
                    cues.append(dict(ref=key, start=round((a-start)*scale, 4), end=round((b-start)*scale, 4)))
    return dict(role=plan["role"], cues=cues, audio_allowed=plan.get("audio_allowed", True))
