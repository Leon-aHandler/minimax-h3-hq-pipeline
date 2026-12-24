"""Normalize source notes, V2 film catalogs and user-maintained cards without editing originals."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from datetime import date

STAGES = ("any", "story", "opening", "directing", "camera", "acting", "production", "post", "market")
ENGINES = ("any", "h3", "flow")
EPISODE_ASPECTS = {"开场设计": "opening", "人物动机": "story", "情绪变化": "story",
                   "反转铺垫": "story", "单集结尾": "story"}
PURPOSES = ("research", "create", "execute", "diagnose")
FIELDS = {
    "structure": "story",
    "opening": "opening",
    "staging": "directing",
    "camera": "camera",
    "beat": "story",
    "benchmark": "market",
    "performance": "acting",
    "profile": "acting",
}
STATUSES = ("active", "draft", "deprecated", "failed", "superseded", "expired", "conflict")
# Local discovery vocabulary, never passed to either generation engine.
FACETS = {
    "profiles.pressure": "压着火气 克制情绪 忍住怒气 争执 吵架 火药味 压力",
    "profiles.natural": "背书 念稿 棒读 生硬 念台词 自然交谈 生活化对白 像聊天",
    "profiles.wry": "调侃 开玩笑 玩笑掩饰不安 强颜欢笑 尴尬",
    "rules.objective": "背书 念稿 朗诵 说话目的 对象感 背台词 播音腔",
    "rules.action": "微动作 反应 表情呆板 手部动作",
    "rules.response": "串声 接话 对手戏 插话 嘴唇跟读 口型",
    "rules.stress": "重音 句尾上扬 机械 念稿 播音腔",
    "rules.voice": "声线 音色 变声 角色一致性",
    "rules.breath": "换气 气口 停连 标点 停顿",
    "rules.subtext": "情绪转折 潜台词",
    "structures.mystery": "悬疑 反转 揭晓 伏笔 信息差",
    "structures.choice": "取舍 两难 代价 困境",
    "structures.deadline": "倒计时 限时 紧迫感",
    "structures.parallel": "双线 平行剪辑 交叉剪辑",
    "structures.escalate": "喜剧 升级 荒诞",
    "structures.serial": "连载 单集 连续剧 悬念",
    "openings.friction": "开场冲突 首镜受阻 动作钩子",
    "openings.secret": "观众先知道 信息差 悬念",
    "openings.oddline": "开场反常 反常对白 钩子",
}
STAGE_RULES = {
    "opening": r"开场|开头|开篇|钩子|第一镜|首镜|前三秒|开局",
    "camera": r"摄影|机位|景别|焦距|特写|运镜|镜头语言|构图|光圈|视线匹配|过肩|推镜",
    "directing": r"调度|导演|走位|站位|视线|轴线|走戏|分镜|场面",
    "acting": r"表演|台词|对白|演技|念稿|背书|接话|停顿|对白|重音|口气|嗓音|声线|语气|潜台词",
    "post": r"后期|剪辑|混音|剪映|质检|调色|字幕|音量|配乐|闪避|交付|声画接镜|口型修复",
    "story": r"编剧|故事|剧情|反转|冲突|人物|动机|叙事|主角|剧本|伏笔|结构|戏剧|线索",
    "production": r"H3|节点|推理|生成|显存|采样|二采|一采|种子|ComfyUI|工作流|引擎|Flow|denoise",
    "market": r"榜单|分账|短剧平台|播放|激励|红果|平台|热度|商业化|榜期",
}
ALIASES = [
    ("开场 开头 开篇 首镜 第一镜 钩子 前三秒 起手", "首镜 观众 问题 入场"),
    ("口播 念稿 背书 朗诵 机械 生硬 念台词 读稿 棒读", "生活化 日常交谈 自然 对白 表演 重音 停顿"),
    ("接话 抢话 串声 串台 轮次 对话重叠", "交接声音 说话人 反应"),
    ("画外音 心声 内心独白 内心戏", "心声 沉默 张嘴 发声者"),
    ("跳轴 越轴 反打 视线方向", "轴线 空间 站位 过肩"),
    ("二采 二次采样 二次精修 第二遍 pass2", "二采 denoise 采样"),
    ("一采 首采 首次采样 第一遍 pass1", "一采 采样"),
    ("超清 超分 放大 VSR", "超分 RTX VSR"),
    ("镜头切换 转场 接镜 剪切点", "剪辑 声音 动作"),
    ("商业 收益 收入 赚多少钱 分成", "分账 收入"),
    ("打光 光照 布光 照明", "灯光 光源"),
    ("试错 翻车 避坑 失败 不满意", "失败 误区 风险 失手"),
    ("音画不同步 对嘴 嘴型 对不上", "口型 声音 对齐"),
    ("拧巴 对抗 矛盾 阻力", "目标 阻碍 冲突 选择"),
    ("原生分辨率 尺寸 宽高 分辨率", "尺寸 规格 分辨率"),
    ("用了多久 耗时 花了多久 多长时间", "耗时 秒 时长"),
    ("配置 复现 参数 几步", "参数 复现 步 种子"),
    ("Flow 谷歌 Omni", "Google Flow Omni"),
]


def digest(s):
    return hashlib.sha256(s if isinstance(s, bytes) else s.encode("utf-8")).hexdigest()


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold()


def tokenize(s):
    """Latin identifiers and numbers remain whole. Chinese overlap keeps two-character terms."""
    result = []
    for word in re.findall(r"[\u3400-\u9fff]+|[a-z]+[a-z0-9_]*|[0-9]+(?:\.[0-9]+)?", norm(s)):
        if word.isascii():
            result.append(word.replace(".", "dot"))
            if "_" in word:
                result.extend(t for t in word.split("_") if t)
        elif len(word) == 1:
            result.append(word)
        else:
            result.extend(word[i : i + 2] for i in range(len(word) - 1))
    return result


def infer_stage(s, default="any"):
    return next((k for k, v in STAGE_RULES.items() if re.search(v, s, re.I)), default)


def classify(path, heading, body):
    name = Path(path).stem
    folder = path.split("/")[-2] if "/" in path else ""
    if folder == "docs":
        if name.startswith("dialogue"):
            return "acting"
        if name.startswith("shared-post"):
            return "post"
        if name == "google-flow-omni" and re.search("后期|质检|剪辑|混音|交付", heading):
            return "post"
        return "production"
    if folder.startswith("00-"):
        return {"01": "story", "02": "opening", "03": "directing", "04": "camera"}.get(
            name[:2], infer_stage(name)
        )
    if folder.startswith("01-"):
        return "market"
    if folder.startswith("02-"):
        return infer_stage(heading, "post" if "接镜" in name else "story")
    if folder.startswith("03-"):
        return "production"
    if folder.startswith("04-"):
        return "post"
    return infer_stage(name + " " + heading, infer_stage(body[:80]))


def plain(s):
    s = re.sub(r"!?\[([^\]]*)\]\([^)\n]*\)", r"\1", s)
    return s.replace("**", "").replace(chr(96), "").strip()


def trim_parts(text, size=360):
    while len(text) > size:
        end = max(text.rfind(c, size // 2, size) for c in "。；！？\n ") + 1 or size
        yield text[:end].strip()
        text = text[end:]
    if text.strip():
        yield text.strip()


def source_card(path, title, txt, line, **kwargs):
    tags = kwargs.pop("tags", [])
    stage = kwargs.pop("stage", "any")
    engine = kwargs.pop("engine", "any")
    status = kwargs.pop("status", "active")
    level = kwargs.pop("level", "K1")
    ref = kwargs.pop("ref", "")
    anchor = ref or digest(title + "\n" + txt)[:20]
    cid = kwargs.pop("id", "src-" + digest(path + "#" + anchor)[:20])
    return dict(
        id=cid,
        source=path,
        title=title,
        text=txt,
        line=line,
        stage=stage,
        engine=engine,
        level=level,
        status=status,
        context=kwargs.pop("context", ""),
        tags=tags,
        ref=ref,
        version=str(kwargs.pop("version", "1")),
        **kwargs,
    )


def markdown(path, raw):
    name = Path(path).stem
    chapter = ""
    subtitles = {}
    i = 0
    rows = raw.splitlines()
    date_match = re.search(r"20\d\d-\d\d-\d\d", path)
    nav = name.lower() == "readme"
    table_header = ""
    parents = []
    fence = False
    while i < len(rows):
        line = i + 1
        s = rows[i].strip()
        i += 1
        if s.startswith(("~~~", chr(96) * 3)):
            fence = not fence
            continue
        if fence:
            continue
        if s.startswith("#"):
            depth = len(s) - len(s.lstrip("#"))
            label = plain(s[depth:].strip())
            if depth == 1:
                name = label
                subtitles.clear()
            else:
                subtitles = {d: v for d, v in subtitles.items() if d < depth}
                subtitles[depth] = label
            chapter = " · ".join(subtitles.values())
            table_header = ""
            m = re.match(r"^([a-z][a-z_0-9-]*)\s*·", label)
            if m and "00-影视制作V2" in path:
                parts = []
                while i < len(rows) and not rows[i].startswith("#"):
                    parts.append(rows[i])
                    i += 1
                s = "\n".join(v for v in parts if v.strip())
                if not s:
                    continue
            else:
                continue
        if not s or s.startswith(("<!--", "~~~", chr(96) * 3, "[首页]", "[知识库首页]")):
            continue
        if s.startswith("|") and i < len(rows) and re.match(r"^\s*\|\s*:?--", rows[i]):
            table_header = plain(s)
            i += 1
            continue
        if not s.startswith("|"):
            table_header = ""
        txt = plain(s)
        if len(txt) < 4 or not re.search(r"[\u3400-\u9fffA-Za-z]", txt):
            continue
        if re.fullmatch(r"(?:\[.+?\]\(.*?\)\s*[·、]?\s*)+", s):
            continue
        if txt.startswith(("http://", "https://", "& ", "$env:")):
            continue
        section = chapter or name
        title = name + (" › " + chapter if chapter else "")
        stage = classify(path, section, txt)
        if "00-影视制作V2/" in path and "前三集" in path and txt.startswith("|"):
            series = re.match(r"《([^》]+)》", name)
            episode = re.match(r"第\s*(\d+)\s*集", chapter)
            aspect = txt.split("|", 2)[1].strip()
            if series and episode and aspect in EPISODE_ASPECTS:
                stage = EPISODE_ASPECTS[aspect]
                title = f"《{series[1]}》第{int(episode[1])}集 · {aspect}"
        h3 = bool(re.search(r"\b(?:pi-)?h3\b|H3|ComfyUI|FL2VA|T2VA", name + " " + chapter, re.I))
        flow = bool(re.search(r"Google Flow|Flow Omni|^Flow ", name + " " + chapter, re.I))
        engine = "any" if h3 == flow else "h3" if h3 else "flow"
        if path.startswith("docs/"):
            engine = (
                "flow"
                if path.endswith("google-flow-omni.md")
                else "any"
                if path.startswith(("docs/shared-post", "docs/dialogue"))
                else "h3"
            )
        status = "active"
        level = "K0" if nav else "K1"
        tags = []
        if "00-影视制作V2" in path or "02-剧本与分镜" in path:
            level = "K2"
        if path.startswith("docs/"):
            level = "K2"
        if re.search("待试拍|尚未实测|待测试|仍待验证|尚未试拍", txt):
            status = "draft"
        if re.search("已废弃|不再适用|已被取代|禁止复用", txt):
            status = "deprecated"
        elif re.search("用户不满意|实测失败|未通过验收|用户已否决", txt):
            status = "failed"
        if "二采实跑" in name and re.search("复现条件|实跑|成片与可复现证据", chapter) and status == "active":
            level = "K3"
        if re.search("避坑|失败|失手|不满意|未选|问题|误区", section + " " + txt):
            tags.append("避坑")
        if nav:
            tags.append("目录")
        key = re.match(r"^([a-z][a-z_0-9-]*)\s*·", chapter)
        if key and "00-影视制作V2" in path:
            tags.append(key.group(1))
        if "二采" in txt:
            tags.append("二采")
        if "一采" in txt:
            tags.append("一采")
        if re.search("denoise|种子|采样器", txt, re.I):
            tags.append("采样参数")
        if re.search(r"\d+×\d+", txt):
            tags.append("分辨率")
        if date_match:
            tags.append(date_match.group())
        # Nearby text is for expanding a hit, never treated as the card's evidence.
        context = table_header or plain(" ".join(rows[max(0, line - 3) : line - 1] + rows[i : i + 1]))[:350]
        for piece in trim_parts(txt):
            parents.append(
                source_card(
                    path,
                    title,
                    piece,
                    line,
                    stage=stage,
                    engine=engine,
                    context=context,
                    tags=tags,
                    status=status,
                    level=level,
                    evidence=re.findall(r"\]\(([^)\n]+)\)", s)[:8],
                )
            )
    yield from parents


def check_card(obj):
    if not isinstance(obj, dict):
        raise ValueError("知识卡必须是对象")
    for k in ("id", "title", "text", "level", "stage", "engine", "version", "status"):
        if not isinstance(obj.get(k), str) or not obj[k].strip():
            raise ValueError(f"知识卡缺少 {k}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", obj["id"]):
        raise ValueError("非法知识卡编号")
    if obj["stage"] not in STAGES or obj["engine"] not in ENGINES or obj["status"] not in STATUSES:
        raise ValueError(f"未知分类 {obj['id']}")
    if not re.fullmatch("K[0-5]", obj["level"]):
        raise ValueError("未知可信度")
    for k in ("evidence", "tags", "supersedes", "related", "projects"):
        if not isinstance(obj.get(k, []), list) or not all(
            isinstance(x, str) and x.strip() for x in obj.get(k, [])
        ):
            raise ValueError(f"{k} 必须为字符串数组")
    if not obj.get("evidence"):
        raise ValueError("知识卡需要来源")
    for level, key in (("K3", "verification"), ("K4", "approval")):
        if obj["level"] >= level and (not isinstance(obj.get(key), str) or len(obj[key].strip()) < 4):
            raise ValueError(f"{level} 需要可追溯的 {key} 记录")
    projects = {norm(p.strip()) for p in obj.get("projects", [])}
    if obj["level"] == "K5" and (len(projects) < 2 or obj["stage"] == "any"):
        raise ValueError("K5 需要跨项目验证并指定制作环节")
    if "key" in obj and (not isinstance(obj["key"], str) or not obj["key"].strip() or "value" not in obj):
        raise ValueError("知识参数需同时给出 key 和 value")
    if obj["id"] in obj.get("supersedes", []):
        raise ValueError("知识卡不可替代自己")
    if obj.get("expires"):
        date.fromisoformat(obj["expires"])
    if len(obj["text"]) > 1800:
        raise ValueError("请按独立知识点拆分超过 1800 字的知识卡")
    return obj


def structured(path, raw):
    doc = json.loads(raw)
    if doc.get("schema") == "film-kb/v2":
        for card in doc["cards"]:
            obj = check_card(card)
            line = next((n for n, r in enumerate(raw.splitlines(), 1) if json.dumps(obj["id"]) in r), 1)
            fields = {
                k: obj[k]
                for k in (
                    "id",
                    "tags",
                    "status",
                    "engine",
                    "level",
                    "stage",
                    "version",
                    "evidence",
                    "approval",
                    "verification",
                    "related",
                    "projects",
                    "expires",
                    "supersedes",
                    "key",
                    "value",
                    "scope",
                    "conditions",
                    "exclude",
                    "context",
                    "film",
                    "updated",
                )
                if k in obj
            }
            yield source_card(path, obj["title"], obj["text"], line, **fields)
        return
    version = doc.get("version", 1)
    if path.endswith("film_v2.json"):
        if version != 2:
            raise ValueError("需要 film_v2.json 版本 2")
        for section in ("structures", "beats", "openings", "staging", "camera", "benchmarks"):
            for k, v in doc[section].items():
                if not v.get("sources") or set(v["sources"]) - doc["sources"].keys():
                    raise ValueError(f"{section}.{k} 来源缺失")
                if section == "structures" and (not v.get("beats") or set(v["beats"]) - doc["beats"].keys()):
                    raise ValueError(f"{section}.{k} 节拍缺失")
    for group, items in doc.items():
        if not isinstance(items, dict) or group == "meta":
            continue
        field = group.rstrip("s")
        stage = (
            "acting"
            if path.endswith("dialogue.json")
            else FIELDS.get(field, "market" if group == "benchmarks" else "any")
        )
        for key, item in items.items():
            if not isinstance(item, dict):
                continue
            fields = [str(v) for k, v in item.items() if k not in ("sources", "url") and isinstance(v, str)]
            if item.get("beats"):
                fields.append(" → ".join(item["beats"]))
            if not fields:
                continue
            title = ("对白表演" if stage == "acting" else "影视制作 V2") + " › " + group + " › " + key
            if group == "benchmarks" and "checks_by_stage" in item:
                from film_school import episode_checks

                fields.extend(episode_checks(item, key))
                title += " · " + item["label"]
            line = next(
                (
                    n
                    for n, r in enumerate(raw.splitlines(), 1)
                    if re.search(r'^\s*"' + re.escape(key) + r'"\s*:', r)
                ),
                1,
            )
            refs = item.get("sources", [])
            if not isinstance(refs, list):
                refs = [refs]
            src = doc.get("sources", {})
            evidence = [
                src.get(r, {}).get("url", r)
                if isinstance(src, dict) and isinstance(src.get(r), dict)
                else str(r)
                for r in refs
            ]
            if group == "sources":
                evidence = [item["url"]] if item.get("url") else []
            film = {field: key} if field in FIELDS and field != "profile" else {}
            ref = group + "." + key
            yield source_card(
                path,
                title,
                "\n".join(fields),
                line,
                stage=stage,
                level="K0" if group == "sources" else "K2",
                ref=ref,
                version=version,
                tags=[key, group, *refs, *FACETS.get(ref, "").split()],
                evidence=evidence,
                film=film,
                source_ids=refs,
            )


def read_source(path, data):
    raw = data.decode("utf-8-sig")
    seen = set()
    for card in structured(path, raw) if path.endswith(".json") else markdown(path, raw):
        if card["id"] in seen:
            if card["id"].startswith("src-"):
                continue
            raise ValueError("重复编号 " + card["id"])
        seen.add(card["id"])
        card["revision"] = digest(
            json.dumps(
                {k: v for k, v in card.items() if k not in ("line", "context")},
                sort_keys=True,
                ensure_ascii=False,
            )
        )[:16]
        yield card
