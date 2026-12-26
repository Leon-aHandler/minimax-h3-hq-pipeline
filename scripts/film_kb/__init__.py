"""Film KB. No network clients and no generative calls on the search path."""

import json
import re
import time
from .ingest import ALIASES, ENGINES, STAGES, PURPOSES, norm, tokenize, digest, FACETS, EPISODE_ASPECTS
from .neural import neural
from .store import Store, passage, readmeta

STOP = set(
    "什么 怎样 么样 为什 如何 为什么 时候 多少 是什 问题 一个 怎样 怎么 这个 那个 哪个 哪些 可以 的是 是否 到底 我想 一下 如果 应该 需要 呢 了吗 有没有 本机 的 有 和 了 是 在 怎么办".split()
)


def terms(q):
    return list(dict.fromkeys(x for x in tokenize(q) if x not in STOP and (len(x) > 1 or x.isdigit())))


def expansion(q):
    return " ".join(out for words, out in ALIASES if any(w.lower() in q for w in words.split()))


def match_query(tokens):
    return " OR ".join('"' + x + '"' for x in tokens[:96])


def votes(db, ids):
    # Per-revision choices only. Feedback text remains in the local journal.
    rows = db.execute(
        """SELECT c.n,j.verdict,j.query FROM cards c JOIN journal j
        ON j.id=c.id AND c.rev=j.rev WHERE c.n IN ("""
        + ",".join("?" for _ in ids)
        + """)
        AND j.verdict!='saved' ORDER BY j.seq""",
        list(ids),
    )
    out = {}
    for n, action, q in rows:
        if action == "review":
            out.pop(n, None)
        elif out.get(n, ("",))[0] != "failed":
            out[n] = (action, q)
    return out


def adjust_feedback(entry, q, purpose):
    if not entry:
        return 0.0
    verdict, query = entry
    share = set(terms(query)) & set(terms(q))
    if verdict == "failed":
        return 1.5 if purpose == "diagnose" else -1.8
    if query and not share:
        return 0.0
    return {"useful": 0.65, "liked": 1.05, "irrelevant": -1.6}.get(verdict, 0.0)


_EPISODE_DIGITS = str.maketrans("一二三四五六七八九", "123456789")
_EDITION = re.compile(r"第\s*([零〇一二三四五六七八九十百两\d]+)\s*([季部集])")
_BENCHMARK_EPISODE = re.compile(r" · ([^·]+) · 第(\d+)集$")


def _editions(text):
    def canonical(m):
        n = m[1].translate(_EPISODE_DIGITS) if len(m[1]) == 1 else m[1]
        return "第" + (n.lstrip("0") or "0") + m[2]

    return _EDITION.sub(canonical, text)


def _episode_scope(db, q):
    """Only constrain named episode lookups. Generic questions about writing a first episode stay open."""
    if not _EDITION.search(q):
        return None
    quoted = re.findall(r"《([^》]+)》", q)
    if len(quoted) > 1:
        return None
    titles = set()
    for row in db.execute("SELECT c.body FROM cards c JOIN refs USING(n) WHERE refs.ref GLOB 'benchmarks.*'"):
        label = _BENCHMARK_EPISODE.search(json.loads(row[0])["title"])
        if label:
            titles.add(norm(label[1]))
    if not titles:
        return None
    name = quoted[0].strip() if quoted else max((t for t in titles if t in q), key=len, default="")
    if not name:
        return None
    sequel = re.search(re.escape(name) + r"》?\s*([2-9]\d*)\s*第", q)
    if sequel:
        name += sequel[1]
    versions = _EDITION.findall(_editions(q))
    episodes = {"第" + n + unit for n, unit in versions if unit == "集"}
    editions = {"第" + n + unit for n, unit in versions if unit != "集" and n != "1"}
    if not episodes and not editions:
        return None
    return name, episodes, editions, name in titles


def _in_scope(c, scope):
    name, episodes, editions, known = scope
    # These constraints belong to one entry. A sibling episode mentioned in the body is not evidence.
    heading = c["title"]
    if c["ref"].startswith("sources."):
        heading = next((line for line in c["text"].splitlines() if " · 第" in line), heading)
        if not heading.startswith(name + " · 第"):
            return False
    elif not known and not c["ref"]:
        # A separate project may only mention its title and episode inside a note.
        heading += "\n" + c["text"]
    heading = _editions(norm(heading))
    quoted = re.findall(r"《([^》]+)》", heading)
    episode = _BENCHMARK_EPISODE.search(heading)
    if episode and episode[1] != name:
        return False
    if not (name in quoted if quoted else name in heading):
        return False
    versions = {"第" + n + unit for n, unit in _EDITION.findall(heading)}
    return editions <= versions and (not episodes or bool(versions & episodes))


def evidence_match(q, c):
    """Reward a specific problem or measurement after reranking the candidate pool."""
    text = c["text"]
    if text.startswith("|") and c["stage"] in ("story", "opening", "directing", "camera", "acting"):
        problem = text.split("|", 2)[1].strip()
        if re.search("如何|怎么|怎样|表现|看出|拍出", q) and any(
            part in q for part in re.findall(r"(?=([\u3400-\u9fff]{3}))", problem)
        ):
            return 0.65
    # A matching heading alone cannot establish the values in a measurement series.
    if re.search("实际|实测|具体|哪几", q) and re.search(r"\d+(?:[、,，]\s*\d+){2,}", text):
        section = c["title"].partition(" › ")[2]
        if any(part in q for part in re.findall(r"(?=([\u3400-\u9fff]{4}))", section)):
            return 1.15
    return 0.0


def structured_score(q, c):
    text = c["text"]
    boost = 0.0
    if re.search("几步|步数|denoise|种子|采样器|降噪强度", q):
        if "采样参数" in c["tags"]:
            boost += 1.2
        if re.search(r"\d+\s*步", text):
            boost += 0.4
    if re.search("尺寸|宽高|分辨率", q) and "分辨率" in c["tags"]:
        boost += 0.95
    if "二采" in q and "一采" not in q and "二采" in text:
        if "VSR" not in q.upper() and re.search(r"VSR|左右并排", text, re.I):
            boost -= 0.8
        elif re.search("二采原片|采样参数|denoise", text, re.I):
            boost += 0.65
    if re.search("实际|实测|实跑|复现", q) and c["level"] >= "K3":
        boost += 0.6
    if "目录" in c["tags"]:
        boost -= 7.0
    if c["ref"].startswith("sources.") and not re.search(
        r"原文|出处|哪[门套个]|作者|来源|课|讲师|视频|资料", q
    ):
        boost -= 2.0
    if any(word in q for word in FACETS.get(c["ref"], "").split()):
        boost += 1.9
    if "前三集" in c["source"] and any(c["title"].endswith(" · " + a) and a in q for a in EPISODE_ASPECTS):
        boost += 2.0
    # An opening synonym in a neighbouring episode should not outweigh an explicit episode.
    if c["ref"].startswith("benchmarks.") and "集" in q:
        episode = _BENCHMARK_EPISODE.search(c["title"])
        if episode:
            name, number = episode.groups()
            quoted = re.findall(r"《([^》]+)》", q)
            title = "《" + norm(name) + "》" if quoted else norm(name)
            pattern = re.escape(title) + r"[\s·]*(?:第1[季部]\s*)?第" + number + "集"
            if re.search(pattern, _editions(q)):
                boost += 2.0
    if c["stage"] == "opening" and re.search(r"钩子|开场|开篇|开头", q):
        boost += 0.9
    if c["stage"] == "acting" and re.search(r"演法|演出|演得|演技|背书|棒读|念稿|播音腔|台词自然", q):
        boost += 1.9
    if "一采" in q and "二采" not in q:
        if re.search(r"^[-| ]*一采", text):
            boost += 1.2
        if "二采" in text:
            boost -= 1.0
    if re.search("公式|怎么算|如何计算|计算方法|怎么算出|相乘|乘以", q):
        if re.search(r"[×÷=＋]|乘以|除以", text):
            boost += 2.4
        if text.count("×") >= 2:
            boost += 1.7
    if re.search("怎么|如何|怎样", q) and re.search("表现|表达|看出|拍出|塑造|描写|体现|展现|设计|写出", q):
        if c["stage"] in ("story", "directing", "opening", "acting"):
            boost += 1.1
        if c["stage"] == "market":
            boost -= 1.2
    if "留白" in q and "留白" in text:
        boost += 0.7
    if re.search("种子|seed", q) and re.search(r"\d{8,}", text):
        boost += 0.8
    if re.search("复现|实测|参数|种子|帧数", q):
        for title in re.findall("《([^》]+)》", q):
            if title in norm(text):
                boost += 1.0
    if "开场" in q and "开场" not in text and c["stage"] == "post":
        boost -= 0.6
    if c["source"].endswith("dialogue.json") and re.search("说话|台词|对话|表演|声线|重音|换气|接话|盲听", q):
        boost += 0.65
    return boost


# A similar project is not evidence about a different device, year, award or measurement.
_SPECIFIC = re.compile(
    r"(?<!\d)(?:20\d{2})(?=年|[-/]\d)|(?<![a-z0-9])(?:rtx|gtx|rx|a|h|m|intel|ryzen)\s*[-]?\s*\d{1,5}(?:\s*(?:ti|super|max|pro|ultra))?(?![a-z0-9])"
    r"|\b[a-f0-9]{16,64}\b|(?<![a-z0-9])(?:bv|s\d+e)[a-z0-9]{5,}|(?<!\d)\d{8,}(?!\d)"
    r"|[\w-]+\.(?:safetensors|ckpt|onnx|gguf|pth|yaml)\b"
)
_ATTR = re.compile(
    r"[\u4e00-\u9fff]{1,3}(?:率|榜首|单价|票房|排名|编号|批号|获奖|序列号|发票号|许可证号|手机号|身份证号|账号|联系方式|地址|签名|保修期|保质期|合同价|密码)"
)
_REQUIRED_DETAILS = re.compile(
    r"姓名|名册|通讯录|地址|联系方式|手机号码|身份证号|银行卡号|合同编号|授权编号|签约金额|"
    r"片酬|净利润|净收入|预算总额|违约金|发票号|上线日期|首播日期|真实姓名|身份证明|"
    r"序列号|厂商|保修期|实际成交价|售出数量|开机日期|杀青日期|收视率|完播率|转化率|"
    r"(?:法|德|粤|闽南|西班牙|意大利|葡萄牙|俄|韩|日|泰|越南|阿拉伯|印地|荷兰|波兰|土耳其)(?:语|文(?!件|档|章))版?"
)

# A title match alone carries little information for fact lookups. Require the requested
# kind of datum in the evidence itself. Units in a table heading apply to its rows.
_QUANTITY = re.compile(
    r"多少|几(?:秒|分钟|小时|次|名|人|张|个点|帧|步|元|万|天|条|张|组|段|套|回|遍)|多大|多长|多高"
)
_NUMBER = r"(?:\d+(?:[.,]\d+)*|[零一二三四五六七八九十百千万两]+)"
_UNITS = [
    (r"帧(?!率)", r"帧|frames?|fps"),
    (r"秒|分钟|小时|毫秒", r"秒|分钟|小时|ms\b|s\b|\d:\d"),
    (r"人|名|位", r"人|名|位"),
    (r"元|万|块", r"元|万|块|人民币|￥"),
    (r"次|遍|回", r"次|遍|回|个|声|组|轮|take"),
    (r"(?:k|m|g|t)i?b|字节", r"(?:k|m|g|t)i?b|字节"),
    (r"厘米|毫米|米|cm|mm", r"厘米|毫米|米|cm|mm"),
    (r"点数|积分|学分|分数", r"点数|积分|学分|分数|credits?"),
    (r"步", r"步|steps?"),
    (r"度(?!量)|摄氏度", r"度|°|℃"),
    (r"百分比|百分之", r"%|百分之"),
]


def factual_support(q, hits):
    # Stronger evidence is needed for assertions about an actual project than for
    # open-ended brainstorming. This is an empirical ranking threshold, not a probability.
    first = hits[0]
    asks_for_fact = re.search(
        r"多少|第几|几(?:人|分|遍|次|个|张|台|天|秒|分钟|帧|步|部|条|场)|何时|哪(?:组|版|一部|天|家|年|位)"
        r"|叫什么|是谁|是哪个|在哪[儿里]|什么(?:名字|奖|型号|价格|版本|时间|日期|配置)|实际[用花]|实测[为是]|准确[值数]",
        q,
    )
    creative = re.search(r"怎么|如何|怎样|建议|练习方法|写法|构思|试一试|好不好|能不能", q)
    if (
        asks_for_fact
        and not creative
        and len(terms(q)) >= 5
        and first["score"] < 5.0
        and first.get("relevance", 0.0) != 0.0
    ):
        return "相关度足以提供创作线索，但不足以核实具体事实"
    quantitative = bool(_QUANTITY.search(q))
    literal = bool(
        re.search(
            r"是什么|是哪|给出|实际|具体|精确|确切|准确|真实|实测|原文|实付|实收|用的什么|什么时候|叫什", q
        )
    )
    if not (quantitative or literal):
        return ""
    near = [c for c in hits[:5] if c["source"] == first["source"] and c["score"] >= first["score"] - 4]
    rows = [norm(c["text"] + (" " + c["context"] if c["context"].startswith("|") else "")) for c in near]
    proof = "\n".join(rows)
    if quantitative:
        if not re.search(_NUMBER, proof):
            return "相关原文缺少可核对的数值"
        for unit, alternatives in _UNITS:
            if re.search(r"(?:多少|几)\s*(?:" + unit + r")", q):
                if not re.search(
                    _NUMBER
                    + r"\s*(?:"
                    + alternatives
                    + r")|(?:"
                    + alternatives
                    + r")\s*[:=约]?\s*"
                    + _NUMBER,
                    proof,
                ):
                    return "原文没有所问单位的测量或计数记录"
    # Preserve edition constraints even when only a different release is indexed.
    for version in re.findall(
        r"第[一二三四五六七八九十百\d]+(?:季|集|期)|(?:[248]k|prores|hevc|av1|dci-p3|hdr10|dolby vision)(?![a-z0-9])",
        q,
    ):
        if _editions(version) not in _editions(proof) and _editions(version) not in _editions(norm(first["title"])):
            return "未找到对应的集数或交付格式"
    # Distinguish actual observations from a proposed experiment with no observations.
    if (
        quantitative
        and re.search("待盲看|尚未实测|待验收|尚未试拍|只完成了离线预检", rows[0])
        and re.search("实测|实际|结果|正确|达标", q)
    ):
        return "找到的是计划或预检，缺少实测结果"
    # Exact attribute names in the question need a trace in the answer or its column heading.
    for key in re.findall(
        r"品牌|型号|器材清单|色号|色值|照度|焦距|光圈|快门速度|海拔|成本价|文件大小|版本号|总人数|平均成绩|帧号|积分|票价|工资|签约费|出场费|截止日期",
        q,
    ):
        aliases = {
            "帧号": r"\d+\s*帧|帧\s*\d+|frame|帧号",
            "焦距": r"焦距|焦段|mm|毫米",
            "光圈": r"光圈|f[/\d]",
            "文件大小": r"[kmgt]i?b\b|文件大小|字节",
            "型号": r"型号|[a-z][- ]?\d{2,}",
            "积分": r"积分|credits?|点数",
            "版本号": r"\d+\.\d+|版本号",
        }
        if not re.search(aliases.get(key, key), proof):
            return "相似案例中没有所问的属性"
    # Low-scoring semantic matches often answer a different question about the same project.
    if (quantitative or literal) and first["relevance"] < -1.5 and first["score"] < 1.25:
        return "现有记录不足以确认该事实"
    return ""


def missing_support(query, hit, pool):
    """Hard constraints use documents in the eligible set, never a global positive match."""
    q = norm(query)
    compact = lambda x: re.sub(r"[\s-]+", "", norm(x))
    explicit = [m.group() for m in _SPECIFIC.finditer(q) if m.group() not in ("h3", "h 3")]
    candidate_text = lambda c: " ".join((c["source"], c["title"], c["text"], c["context"]))
    # A work's title does not establish the existence of its cast, releases or financial data.
    # Check concrete attributes together in the same source, including adjacent rows.
    if re.search(r"给出|查找|列出|谁|多少|何时|什么|实际|具体|实拍|真实|实测|哪|提供|告诉|查询", q):
        required = [v.rstrip("版") for v in _REQUIRED_DETAILS.findall(q)]
        if required:
            same_source = norm(" ".join(candidate_text(c) for c in pool if c["source"] == hit["source"]))
            if any(v not in same_source for v in required):
                return "同一来源未提供所问的具体属性"
    # A hardware condition can be in the report's configuration section, not the metrics row.
    if explicit:
        by_doc = {}
        for c in pool:
            by_doc.setdefault(c["source"], []).append(candidate_text(c))
        supported = {
            p
            for p, rows in by_doc.items()
            if all(compact(key) in compact(" ".join(rows)) for key in explicit)
        }
        if not supported:
            return "缺少符合指定年份、型号或标识的原文"
        if hit["source"] not in supported:
            return "最高相关记录与指定版本不一致"
    if re.search("多少|几秒|几张|哪[个些一]|是谁|什么型号|实际|真实|实测|查询|具体", q):
        material = norm(" ".join(candidate_text(c) for c in pool))
        for match in _ATTR.finditer(q):
            # Ignore incidental modifiers before an attribute name.
            term = match.group()[-2:]
            if term not in material:
                return "未在候选资料找到所问指标"
        if re.search(r"双卡|多卡|单卡", q) and not any(
            word in material for word in re.findall(r"双卡|多卡|单卡", q)
        ):
            return "未找到对应设备配置"
    return ""


def restrictions(engine, stage, purpose, min_level):
    conditions = ["level>=?", "status NOT IN ('expired','superseded','deprecated','conflict')"]
    values = ["K" + str(max(min_level, {"create": 1, "execute": 5}.get(purpose, 0)))]
    if purpose == "execute":
        conditions.append("status='active'")
    elif purpose == "create":
        conditions.append("status!='failed'")
    if engine != "any":
        conditions.append("engine IN ('any',?)")
        values.append(engine)
    if stage != "any":
        conditions.append("stage=?")
        values.append(stage)
    return " AND ".join("c." + v for v in conditions), values


# Distinctive editing terms often occur in dialogue examples too. Include the matching
# craft cards in the reranker pool without suppressing real examples or bypassing filters.
HOOK_LANGUAGE = {
    "DH-UNFINISHED": r"没说完|话说一半|话到嘴边|欲言又止|未尽之言|半句话|未完成信息",
    "DH-FAIL-SPOILER": r"剧透|提前(?:揭晓|说破|露底|泄露)|泄露答案|过早揭|说漏",
    "DH-TAXONOMY": r"钩子.{0,4}(?:分类|密度|类型|哪些|是什么)|什么是.{0,4}钩子",
    "DH-FAIL-DENSITY": r"钩子.{0,6}(?:过密|太多|堆砌|过量)|刺激过度|每镜都|每个镜头都",
    "DH-LEAD": r"先声后画|先声夺人|声音先行|先听后看|声.{0,6}先于画面",
    "DH-SYNC": r"声画同步钩子|动作声.{0,4}(?:落点|对齐)|接触声同步",
    "DH-CONTRAST": r"声画反差|声画对位|声画不一致|音乐.{0,6}反差",
    "DH-MOTIF": r"重复声音|声音记忆|声音母题|声音动机|反复出现的声音",
    "DH-SPACE": r"声音方位|声音远近|脚步声.{0,5}(?:逼近|由远及近)",
    "DH-ASYMMETRY": r"声音信息差|信息差声音|观众先听|只有观众听",
}


def snapshot(db):
    return digest("|".join([readmeta(db, "signature"), readmeta(db, "last_review", "0"),
                            readmeta(db, "model"), "rank-v2.6"]))


class KnowledgeBase(Store):
    def hook_candidates(self):
        """Batch lookup of reviewed V2 hook rules in one read transaction. Never include personal notes."""
        self.ensure()
        with self.lock, self.connect() as db:
            db.execute("BEGIN")
            rows = db.execute("""SELECT n,body,level FROM cards
                WHERE source='knowledge/cards/drama-hooks.json' AND status='active'
                AND engine='any' AND level>='K2' ORDER BY id""").fetchall()
            rejected = votes(db, [r[0] for r in rows]) if rows else {}
            return snapshot(db), [
                dict(json.loads(body), level=level) for n, body, level in rows
                if rejected.get(n, ("",))[0] != "failed"
            ]

    def search(self, query, limit=5, engine="any", stage="any", purpose="research", min_level=0):
        if not isinstance(query, str) or not 0 < len(query.strip()) <= 1000:
            raise ValueError("请输入 1 至 1000 个字符")
        if engine not in ENGINES or stage not in STAGES or purpose not in PURPOSES:
            raise ValueError("未知引擎、阶段或用途")
        if type(limit) != int or not 1 <= limit <= 20 or type(min_level) != int or not 0 <= min_level <= 5:
            raise ValueError("结果数量或可信等级超出范围")
        start = time.perf_counter()
        q = norm(query.strip())
        self.ensure()
        with self.lock, self.connect() as db:
            db.execute("BEGIN")
            version = snapshot(db)
            results, diagnostic = self.retrieve(db, q, limit, engine, stage, purpose, min_level)
        return dict(
            hits=results,
            abstained=not results,
            mode="hybrid" if self.dense else "lexical",
            elapsed_ms=round(1000 * (time.perf_counter() - start), 2),
            snapshot=version,
            reason="找到相关证据"
            if results
            else diagnostic.get("missing", "没有足够的适用证据。请检查版本、引擎或问题范围。"),
            diagnostics=diagnostic,
        )

    def retrieve(self, db, q, limit, engine, stage, purpose, min_level):
        where, args = restrictions(engine, stage, purpose, min_level)
        scope = _episode_scope(db, q)
        if scope:
            q = re.sub(r"第1[季部]", "", _editions(q))
        query_terms = terms(q)
        extra = terms(expansion(q))
        if not query_terms and len(q.strip()) == 1:
            query_terms = tokenize(q)

        def fts(tokens):
            if not tokens:
                return {}
            sql = (
                """SELECT terms.rowid,bm25(terms,1.5,2,1.25)
                FROM terms JOIN cards c ON c.n=terms.rowid WHERE terms MATCH ? AND """
                + where
                + """
                ORDER BY 2,terms.rowid LIMIT 100"""
            )
            return {r[0]: -r[1] for r in db.execute(sql, [match_query(tokens), *args])}

        lex = fts(query_terms)
        alias = fts(extra)
        vec = self.nearest(db, q, 500 if stage != "any" or min_level > 1 else 160)
        direct = set()
        refs = re.findall(
            r"(?<![a-z0-9_])(?:beats|structures|openings|camera|staging|benchmarks|rules|profiles|sources)\.[a-z0-9_-]+",
            q,
        )
        if len(q) < 130:
            direct.update(
                r[0]
                for r in db.execute(
                    "SELECT n FROM cards c WHERE id=? COLLATE NOCASE AND " + where, [q, *args]
                )
            )
            if not direct and db.execute("SELECT 1 FROM cards WHERE id=? COLLATE NOCASE", (q,)).fetchone():
                return [], dict(missing="该编号的记录已失效或不符合筛选条件")
        hook_ids = set(re.findall(r"(?<![a-z0-9_-])dh-[a-z0-9-]+", q))
        if hook_ids:
            marks = ",".join("?" for _ in hook_ids)
            direct.update(row[0] for row in db.execute(
                "SELECT n FROM cards c WHERE id COLLATE NOCASE IN (" + marks + ") AND " + where,
                [*hook_ids, *args],
            ))
            if not direct:
                return [], dict(missing="未找到适用的短剧钩子卡")
        if refs:
            marks = ",".join("?" for _ in refs)
            direct.update(
                r[0]
                for r in db.execute(
                    "SELECT n FROM cards c JOIN refs USING(n) WHERE refs.ref IN (" + marks + ") AND " + where,
                    [*refs, *args],
                )
            )
            if not direct:
                return [], dict(missing="未找到适用的 V2 卡片编号")
        if re.fullmatch(r"src-[a-f0-9]{20}", q) and not direct:
            return [], dict(missing="该编号不在当前索引")
        topics = set() if direct else {ref for ref, pattern in HOOK_LANGUAGE.items() if re.search(pattern, q)}
        relevant = set()
        if topics:
            marks = ",".join("?" for _ in topics)
            relevant = {r[0] for r in db.execute(
                "SELECT n FROM cards c WHERE id IN (" + marks + ") AND " + where, [*topics, *args])}
        pool = set(lex) | set(alias) | set(vec) | direct | relevant
        if not pool:
            return [], {}
        ids = ",".join("?" for _ in pool)
        raw = db.execute(
            "SELECT n,body,level,status,d.payload FROM cards c LEFT JOIN decisions d ON d.id=c.id AND d.rev=c.rev WHERE c.n IN ("
            + ids
            + ") AND "
            + where,
            [*pool, *args],
        ).fetchall()
        candidates = {
            r[0]: json.loads(r[1]) | json.loads(r[4] or "{}") | dict(level=r[2], status=r[3]) for r in raw
        }
        if scope:
            candidates = {i: c for i, c in candidates.items() if _in_scope(c, scope)}
            if not candidates:
                return [], dict(missing="未找到与剧名、季数及集数对应的资料")
        if not candidates:
            return [], {}
        feedback = votes(db, candidates)

        def ranks(mapping):
            return {i: 20 / (20 + j) for j, i in enumerate(k for k in mapping if k in candidates)}

        lr, ar, vr = map(ranks, (lex, alias, vec))
        best = max(lex.values(), default=0.0)

        def fused(i):
            return (
                lr.get(i, 0.0)
                + 0.9 * vr.get(i, 0.0)
                + 0.23 * ar.get(i, 0.0)
                + 0.24 * lex.get(i, 0.0) / (best or 1)
            )

        def adjustment(i):
            c = candidates[i]
            score = structured_score(q, c) + adjust_feedback(feedback.get(i), q, purpose)
            if purpose == "diagnose" and ("避坑" in c["tags"] or c["status"] == "failed"):
                score += 0.9
            if purpose == "create":
                score += int(c["level"][1]) * 0.12
            if i in relevant:
                score += 5.0
            if i in direct:
                score += 25.0
            return score

        def eligible(i):
            if direct and i not in direct:
                return False
            if purpose in ("execute", "create") and feedback.get(i, ("",))[0] == "failed":
                return False
            return True

        front = sorted(
            (i for i in candidates if eligible(i)), key=lambda i: (-fused(i) - 0.11 * adjustment(i), i)
        )
        chosen = list(
            dict.fromkeys(
                [i for i in front if i in direct or i in relevant]
                + front[: max(20, limit * 3)]
                + [i for i in lex if i in candidates and eligible(i)][:10]
                + [i for i in vec if i in candidates and eligible(i)][:10]
            )
        )
        if not chosen:
            return [], {}
        cross = (
            neural().rerank(q, [passage(candidates[i]) for i in chosen])
            if self.dense
            else [0.0] * len(chosen)
        )
        ranked = []
        for i, logit in zip(chosen, cross):
            c = candidates[i]
            sim = vec.get(i, 0.0)
            combined = logit + fused(i) * 1.12 + adjustment(i) + 0.6 * sim
            if not self.dense:
                combined = fused(i) * 4 + adjustment(i)
            combined += evidence_match(q, c)
            reason = []
            if i in direct:
                reason.append("编号匹配")
            if i in relevant:
                reason.append("钩子术语")
            if i in lex:
                reason.append("原词")
            if i in vec:
                reason.append("语义")
            if c["level"] >= "K3":
                reason.append("有实测依据")
            if i in feedback:
                reason.append("历史反馈")
            if self.dense:
                reason.append("模型精排")
            c.update(
                score=round(combined, 4),
                reason=" · ".join(reason),
                relevance=round(logit, 4),
                similarity=round(sim, 4),
                lexical=round(lex.get(i, 0), 4),
            )
            if i in feedback:
                c["feedback"] = feedback[i][0]
            ranked.append(c)
        ranked.sort(key=lambda c: (-c["score"], c["id"]))
        top = ranked[0]
        diag = dict(
            candidates=len(chosen),
            top_logit=top["relevance"],
            similarity=top["similarity"],
            lexical=top["lexical"],
            direct=bool(direct),
        )
        unsupported = missing_support(q, top, list(candidates.values())) or factual_support(q, ranked)
        if not direct and unsupported:
            diag["missing"] = unsupported
            return [], diag
        if (
            not direct
            and self.dense
            and (
                top["relevance"] < -7.75
                or (top["relevance"] < -5.5 and top["similarity"] < 0.50 and top["lexical"] < 7.5)
            )
        ):
            return [], diag
        if not self.dense and not direct and not lex:
            return [], diag
        hits = []
        seen = set()
        for c in ranked:
            key = norm(c["text"]).strip()
            if key in seen:
                continue
            seen.add(key)
            hits.append(c)
            if len(hits) >= limit:
                break
        return hits, diag
