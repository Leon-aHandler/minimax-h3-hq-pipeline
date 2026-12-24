"""CPU-only commercial cinema & pre-flight linter + prompt compiler for Google Flow / Veo workflows.

Validates Flow workflow JSON, compiled plan.json, edit timeline.json, optional
Look Bible (v1.0 & v1.1-commercial), and optional Client Brief before spending
cloud generation credits.

Enforces Flow/Veo-specific commercial cinema discipline (anti-AI-slop, post-only
optical effects, camera-axis physics, sequence rhythm variety, breathing-shot
quota, native audio/text hygiene, subtitle CPS & 9:16 safe-zone clearance, and
credit budget caps) without imposing MiniMax H3-only 3-section tags or 17k+5
frame grids.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from dialogue_direction import flow_shot
from film_school import flow_direction


_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]")
_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
_WORD_CHAR = re.compile(r"[A-Za-z0-9]")

# Standard Flow/Veo commercial credit estimates (credits per second) when explicit quotes absent.
DEFAULT_CREDITS_PER_SECOND: dict[str, float] = {
    "omni 1.2 flash": 3.0,
    "veo 3.1 fast": 3.0,
    "veo 3.1": 5.0,
    "veo 3.1 quality": 8.0,
    "veo 3.1 4k": 10.0,
    "veo 3": 5.0,
    "veo 2": 4.0,
}

SUPPORTED_ASPECT_RATIOS: dict[str, float] = {
    "9:16": 9.0 / 16.0,
    "16:9": 16.0 / 9.0,
    "2.39:1": 2.39,
    "1.85:1": 1.85,
    "4:5": 4.0 / 5.0,
    "1:1": 1.0,
}

# Hard AI-slop buzzwords: bare generic hype tokens that push diffusion/Veo toward synthetic commercial sheen.
HARD_SLOP_BUZZWORDS: dict[str, str] = {
    "masterpiece": "Remove generic hype token; specify blocking, lens focal length, and tactile subject detail.",
    "best quality": "Remove generic hype token; specify lighting ratio and physical surface texture.",
    "8k": "Remove resolution buzzword; describe focus plane and lens rendition instead.",
    "ultra-detailed": "Replace with observable material specifics (linen weave, condensation, brushed aluminum).",
    "ultra-sharp": "Replace with natural lens focus (e.g. 'clean natural focus on eyes'); avoids AI oversharpen/clay.",
    "ultra-crisp": "Remove; triggers synthetic high-frequency micro-contrast and wax/clay artifacts.",
    "photorealistic": "Remove generic buzzword; use grounded live-action cinematography phrasing.",
    "hyperrealistic": "Remove generic buzzword; describe real camera lens, light source, and physics.",
    "cinematic lighting": "Replace with motivated physical light source, Kelvin temperature, key-to-fill ratio, and negative fill.",
    "dramatic lighting": "Replace with concrete key-to-fill ratio (e.g. '6:1 sidelight with negative fill on shadow cheek').",
    "epic": "Replace with concrete spatial depth (foreground/midground/background) and lens perspective.",
    "moody": "Replace with concrete light quality, color temperature, and shadow density.",
    "hollywood style": "Replace with aspect ratio, lens family (spherical/anamorphic), and color script.",
    "movie quality": "Replace with camera support (locked tripod / steady dolly) and motivated lighting.",
    "beautiful bokeh": "Replace with focal length, T-stop, and practical background light sources.",
    "award-winning": "Remove marketing fluff; specify visual storytelling action.",
    "大片质感": "删除空泛形容词，改写为具体焦段、机位载体、光源色温与材质细节。",
    "好莱坞大片": "删除泛风格词，改写为画幅、镜头族、光比与空间纵深调度。",
    "史诗级光影": "替换为具体物理光源方向、色温与明暗光比。",
    "电影级画质": "替换为明确镜头焦段、自然对焦与物理介质描写。",
}

# Optical/texture directives that MUST stay in 12-bit post-production (film_display_prep.py), never baked into Flow/Veo prompts.
POST_ONLY_OPTICAL_TERMS: dict[str, str] = {
    "film grain": "Keep 35mm grain out of Flow generation prompts; apply luma-only grain in 12-bit post (film_display_prep.py).",
    "35mm grain": "Keep grain out of Flow prompts; add luma-only grain in 12-bit post.",
    "authentic grain": "Keep grain out of Flow prompts; add luma-only grain in 12-bit post.",
    "heavy grain": "Keep grain out of Flow prompts; add luma-only grain in 12-bit post.",
    "heavy halation": "Keep halation out of Flow prompts; apply true red-orange halation in 12-bit post.",
    "halation": "Keep halation out of Flow prompts; apply physically modeled halation in 12-bit post.",
    "lens flare": "Avoid baked synthetic lens flares in Flow prompts; control optical bloom in post.",
    "anamorphic flare": "Avoid baked synthetic flares in Flow prompts; control highlight diffusion in post.",
    "vignette": "Keep vignette out of Flow generation prompts; apply uniform lens vignette in post.",
    "deep pores": "Avoid exaggerated pore prompts that trigger clay/wax skin collapse; use 'natural skin texture'.",
    "deep weathered wrinkles": "Avoid exaggerated high-frequency skin prompts; keep facial lighting soft and natural.",
    "raindrops streaming down his": "Place rain on foreground glass/hair tips rather than heavy cheek droplets.",
    "raindrops streaming down her": "Place rain on foreground glass/hair tips rather than heavy cheek droplets.",
    "胶片颗粒": "禁止在生成提示词内烘培胶片颗粒，留到后期 12-bit 光学显影统一添加。",
    "强烈炫光": "避免生成期烘培假炫光，高光柔雾与光晕留到后期统一显影。",
    "镜头炫光": "避免生成期烘培假炫光，高光柔雾与光晕留到后期统一显影。",
    "明显暗角": "避免在单镜生成中烘培暗角，留到后期统一光学暗角以防跨镜不一致。",
}

# Negation prefixes that indicate a term is intentionally suppressed (e.g. "no lens flare", "no film grain").
_NEGATION_BEFORE_EN = re.compile(
    r"(?:no|without|avoid|forbid|zero|never|free of|neither)\s+(?:[a-z0-9-]+\s+){0,3}$",
    re.IGNORECASE,
)
_NEGATION_BEFORE_ZH = re.compile(r"(?:无|没有|不要|禁止|避免|禁用|切忌)[^\n，。；、]{0,6}$")

# Camera motion detectors (both English and Chinese).
CAMERA_AXES: dict[str, tuple[str, ...]] = {
    "push_in": (
        "push-in", "push in", "dolly-in", "dolly in", "dolly inward", "micro-push-in",
        "push slowly", "pushes slowly", "slowly pushes", "slow push", "zoom in", "zooms in",
        "轻推", "慢推", "推近", "推进", "纵深推进", "推镜", "缓缓推",
    ),
    "pull_out": (
        "pull-out", "pull out", "dolly-out", "dolly out", "dolly backward", "pull back",
        "pulls back", "zoom out", "zooms out", "widening into",
        "拉远", "拉开", "缓拉", "拉镜", "后退拉开",
    ),
    "pan": (
        "pan left", "pan right", "slow pan", "whip pan", "pans across", "pan across",
        "横摇", "左摇", "右摇", "平摇",
    ),
    "tilt": (
        "tilt up", "tilt down", "tilts up", "tilts down", "slow tilt",
        "仰摇", "俯摇", "下摇", "上摇",
    ),
    "track": (
        "tracking shot", "track above", "track alongside", "tracks alongside",
        "dolly between", "dolly left", "dolly right", "glide at", "glides alongside",
        "float forward", "creep past", "lateral move", "truck left", "truck right",
        "跟拍", "跟移", "横移", "贴地跟移",
    ),
    "orbit": (
        "orbit", "orbits around", "360 arc", "arc shot",
        "环绕", "弧形移",
    ),
    "crane": (
        "crane up", "crane down", "craning higher", "jib up", "jib down", "descend over",
        "升空", "俯冲", "升降镜", "平稳上升",
    ),
}

STATIC_CAMERA_TOKENS: tuple[str, ...] = (
    "locked", "locked-off", "static", "tripod", "completely steady", "steady focus",
    "stay in one static", "stay in the same", "one uninterrupted locked",
    "固定机位", "保持单镜", "保持镜头稳定", "保持中近景", "三脚架",
)

BGM_SUPPRESS_RE = re.compile(
    r"\b(?:no|without|avoid|zero|never)\b[^.\n]{0,45}\b(?:music|bgm|score|soundtrack|dramatic sound)\b"
    r"|\blocation sounds? only\b"
    r"|(?:无|没有|不要|禁止|避免)[^\n。；]{0,16}(?:配乐|音乐|背景音乐)",
    re.IGNORECASE,
)

TEXT_SUPPRESS_RE = re.compile(
    r"\b(?:no|without|avoid|zero|never)\b[^.\n]{0,45}\b(?:text|captions?|subtitles?|lettering|logos?|watermarks?|words on screen)\b"
    r"|(?:无|没有|不要|禁止|避免)[^\n。；]{0,16}(?:字幕|文字|水印)",
    re.IGNORECASE,
)

AUDIO_SPEC_TOKENS: tuple[str, ...] = (
    "voice", "mandarin", "speaks", "says", "answers", "dialogue", "whisper", "speech",
    "no speech", "no dialogue", "silence", "quiet", "room tone", "hum", "footsteps",
    "footfalls", "rustle", "creak", "scrape", "squeak", "sniff", "mist", "wind",
    "sound", "audio", "foley", "breath", "ambient",
    "普通话", "对白", "台词", "人声", "女声", "男声", "心语", "无对白", "无人说话",
    "不说话", "脚步声", "衣料声", "微风", "环境声", "呼吸", "闷响", "轻响", "喘气",
    "抽气", "碰响", "干声",
)

TURN_TAKING_TOKENS: tuple[str, ...] = (
    "closes his mouth", "closes her mouth", "does not speak", "stays silent",
    "only one voice", "no other voice", "no second voice", "cut to", "hard cut",
    "先后", "闭口", "合唇", "嘴唇不动", "口型不动", "不说话", "不回答", "始终无言",
    "只有当前说话者", "只有说话者动嘴", "不抢话", "听者闭口", "硬切",
    "先女后男", "先男后女", "先女、后男", "严禁同时说话", "不能重叠", "不再说话",
    "只用这一个", "只有她说话", "只有他说话",
)

SAFE_SUBTITLE_STYLES_9X16: set[str] = {
    "douyin_safe_9x16",
    "vertical_safe_9x16",
    "reels_safe_9x16",
    "tiktok_safe_9x16",
}

PROFILES: dict[str, dict[str, Any]] = {
    "commercial_hero_30s": {
        "max_push_in_ratio": 0.45,
        "max_consecutive_push_in": 2,
        "max_consecutive_motion": 2,
        "min_non_dialogue_ratio": 0.30,
        "min_duration_cv": 0.08,
        "max_cps_warn": 16.0,
        "max_cps_error": 18.0,
        "min_9x16_bottom_clearance": 0.22,
        "slop_is_error": True,
    },
    "strong_conflict_short": {
        "max_push_in_ratio": 0.45,
        "max_consecutive_push_in": 2,
        "max_consecutive_motion": 2,
        "min_non_dialogue_ratio": 0.25,
        "min_duration_cv": 0.08,
        "max_cps_warn": 18.0,
        "max_cps_error": 22.0,
        "min_9x16_bottom_clearance": 0.22,
        "slop_is_error": True,
    },
    "kishotenketsu_drama": {
        "max_push_in_ratio": 0.30,
        "max_consecutive_push_in": 2,
        "max_consecutive_motion": 2,
        "min_non_dialogue_ratio": 0.35,
        "min_duration_cv": 0.10,
        "max_cps_warn": 16.0,
        "max_cps_error": 18.0,
        "min_9x16_bottom_clearance": 0.22,
        "slop_is_error": True,
    },
    "visual_poem_essay": {
        "max_push_in_ratio": 0.40,
        "max_consecutive_push_in": 2,
        "max_consecutive_motion": 2,
        "min_non_dialogue_ratio": 0.60,
        "min_duration_cv": 0.12,
        "max_cps_warn": 15.0,
        "max_cps_error": 18.0,
        "min_9x16_bottom_clearance": 0.22,
        "slop_is_error": True,
    },
    "high_density_montage": {
        "max_push_in_ratio": 0.50,
        "max_consecutive_push_in": 2,
        "max_consecutive_motion": 3,
        "min_non_dialogue_ratio": 0.45,
        "min_duration_cv": 0.12,
        "max_cps_warn": 18.0,
        "max_cps_error": 22.0,
        "min_9x16_bottom_clearance": 0.22,
        "slop_is_error": True,
    },
}


def _issue(code: str, severity: str, target: str, message: str, suggestion: str) -> dict[str, str]:
    return {
        "code": code,
        "severity": severity,
        "target_id": target,
        "message": message,
        "suggestion": suggestion,
    }


def _read_structured(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(raw)
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON/YAML object in {path}")
    return data


def _is_negated(text: str, start_idx: int, is_cjk: bool) -> bool:
    prefix = text[max(0, start_idx - 42):start_idx]
    if is_cjk:
        return bool(_NEGATION_BEFORE_ZH.search(prefix))
    return bool(_NEGATION_BEFORE_EN.search(prefix))


def _find_term_hits(text: str, terms: list[str] | tuple[str, ...]) -> list[str]:
    lowered = text.casefold()
    hits: list[str] = []
    for term in terms:
        t_low = term.casefold()
        is_cjk = bool(_HAN.search(term))
        if is_cjk:
            pattern = re.escape(t_low)
        else:
            pattern = r"(?<![a-z0-9])" + re.escape(t_low) + r"(?![a-z0-9])"
        for m in re.finditer(pattern, lowered):
            if not _is_negated(lowered, m.start(), is_cjk):
                hits.append(term)
                break
    return hits


def _has_any_token(text: str, tokens: tuple[str, ...]) -> bool:
    lowered = text.casefold()
    return any(tok.casefold() in lowered for tok in tokens)


def _detect_camera_axes(prompt: str) -> list[str]:
    lowered = prompt.casefold()
    found: list[str] = []
    for axis, tokens in CAMERA_AXES.items():
        for tok in tokens:
            t_low = tok.casefold()
            is_cjk = bool(_HAN.search(tok))
            pat = re.escape(t_low) if is_cjk else (r"(?<![a-z0-9])" + re.escape(t_low) + r"(?![a-z0-9])")
            m = re.search(pat, lowered)
            if m and not _is_negated(lowered, m.start(), is_cjk):
                found.append(axis)
                break
    return found


def _primary_motion(axes: list[str], prompt: str) -> str:
    if axes:
        return axes[0]
    if _has_any_token(prompt, STATIC_CAMERA_TOKENS):
        return "static_locked"
    if "handheld" in prompt.casefold() or "手持" in prompt:
        return "handheld"
    return "unspecified"


def _effective_char_count(line: str) -> int:
    """Count readable characters for subtitle CPS (CJK chars + Latin words/alphanumerics)."""
    stripped = re.sub(r"[\s，。！？、；：“”‘’…,.!?;:\-\(\)\[\]《》]", "", line)
    return len(stripped)


def _normalize_workflow_shots(wf: dict[str, Any]) -> list[dict[str, Any]]:
    """Accept either a Flow workflow JSON (shots list) or a compiled plan.json (jobs dict)."""
    if isinstance(wf.get("shots"), list):
        return [dict(s) for s in wf["shots"] if isinstance(s, dict)]
    if isinstance(wf.get("jobs"), dict):
        return [dict(v, id=v.get("id", k)) for k, v in wf["jobs"].items() if isinstance(v, dict)]
    return []


def _extract_quoted_dialogue(prompt: str) -> list[str]:
    quotes = re.findall(r"[“\"]([^”\"\n]{1,120})[”\"]", prompt)
    return [q.strip() for q in quotes if q.strip()]


def _shot_has_dialogue(shot: dict[str, Any], prompt: str) -> bool:
    if "has_dialogue" in shot:
        return bool(shot["has_dialogue"])
    for edit in shot.get("edits") or []:
        if edit.get("subs"):
            return True
    if _extract_quoted_dialogue(prompt):
        return True
    return False


def _estimate_shot_credits(shot: dict[str, Any], default_model: str) -> float:
    for key in ("actual_credits", "quoted_credits", "estimated_credits"):
        val = shot.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0:
            return float(val)
    model = str(shot.get("model") or default_model or "Omni 1.2 Flash").strip().casefold()
    rate = DEFAULT_CREDITS_PER_SECOND.get(model, 3.0)
    seconds = float(shot.get("seconds") or 4.0)
    outputs = int(shot.get("outputs") or 1)
    return round(seconds * rate * outputs, 2)


def _aspect_from_workflow_or_timeline(wf: dict[str, Any] | None, timeline: dict[str, Any] | None) -> str:
    if isinstance(wf, dict):
        ratio = wf.get("aspect_ratio") or wf.get("ratio")
        if isinstance(ratio, str) and ratio.strip():
            return ratio.strip()
        jobs = wf.get("jobs")
        if isinstance(jobs, dict) and jobs:
            first = next(iter(jobs.values()))
            if isinstance(first, dict) and first.get("ratio"):
                return str(first["ratio"]).strip()
    if isinstance(timeline, dict):
        ratio = timeline.get("aspect_ratio") or timeline.get("ratio")
        if isinstance(ratio, str) and ratio.strip():
            return ratio.strip()
        w = timeline.get("width")
        h = timeline.get("height")
        if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
            ar = w / h
            for name, target in SUPPORTED_ASPECT_RATIOS.items():
                if abs(ar / target - 1.0) < 0.03:
                    return name
        if isinstance(w, int) and w > 0 and w % 18 == 0 and h is None:
            return "9:16"
    return "9:16"


def _strip_post_only_clauses(text: str) -> str:
    """Remove post-only optical clauses (grain/halation/vignette) from Look Bible texture locks before Flow injection."""
    clauses = re.split(r"(?<=[.;,])\s+", text.strip())
    kept = [c for c in clauses if c.strip() and not _find_term_hits(c, list(POST_ONLY_OPTICAL_TERMS.keys()))]
    return " ".join(kept).strip()


def compile_flow_prompt(
    shot: dict[str, Any],
    look_bible: dict[str, Any] | None = None,
    *,
    suppress_bgm: bool = True,
    suppress_text: bool = True,
    style_prefix: str = "",
) -> str:
    """Compile a commercial-grade Google Flow / Veo prompt from a shot spec and optional Look Bible.

    Injects concrete optical, motivated-lighting, negative-fill, and act color-script
    directives while strictly excluding post-only effects (grain, halation, vignette)
    and enforcing clean native audio / zero on-screen text hygiene.
    """
    parts: list[str] = []
    if style_prefix.strip():
        parts.append(style_prefix.strip())

    # 1. Optical & Lighting Spec from Look Bible (front-loaded when no explicit style prefix already states it)
    if isinstance(look_bible, dict):
        opt = look_bible.get("optical_profile") or {}
        light = look_bible.get("lighting_rules") or {}
        opt_bits: list[str] = []
        lens_family = str(opt.get("lens_family") or "").replace("_", " ").strip()
        focal = shot.get("focal_mm")
        if focal is None:
            focals = opt.get("focal_lengths_mm")
            if isinstance(focals, list) and focals:
                focal = focals[0]
        if focal:
            opt_bits.append(f"{focal}mm {lens_family}".strip() if lens_family else f"{focal}mm prime lens")
        elif lens_family:
            opt_bits.append(lens_family)
        dof = str(opt.get("depth_of_field_policy") or "").strip()
        if dof:
            opt_bits.append(dof.rstrip("."))
        rolloff = str(opt.get("highlight_rolloff") or "").replace("_", " ").strip()
        if rolloff:
            opt_bits.append(f"{rolloff} highlight roll-off")
        if opt_bits:
            parts.append("Optics: " + ", ".join(opt_bits) + ".")

        light_bits: list[str] = []
        sources = light.get("motivated_sources")
        if isinstance(sources, list) and sources:
            light_bits.append("motivated lighting from " + " and ".join(str(s).strip() for s in sources[:2] if str(s).strip()))
        k2f = str(light.get("default_key_to_fill_ratio") or "").strip()
        if k2f:
            light_bits.append(f"key-to-fill {k2f}")
        neg_fill = str(light.get("negative_fill_policy") or "").strip()
        if neg_fill:
            light_bits.append(neg_fill.rstrip("."))
        if light_bits:
            parts.append("Lighting: " + "; ".join(light_bits) + ".")

        # Act-level 60-30-10 color script matching shot ID
        sid = str(shot.get("id") or shot.get("shot_id") or "")
        for act in look_bible.get("color_script") or []:
            if not isinstance(act, dict):
                continue
            act_shots = act.get("shot_ids") or []
            if sid and sid in act_shots:
                palette_bits = [
                    f"dominant {act['dominant_60']}" if act.get("dominant_60") else "",
                    f"secondary {act['secondary_30']}" if act.get("secondary_30") else "",
                    f"accent {act['accent_10']}" if act.get("accent_10") else "",
                ]
                palette_bits = [b for b in palette_bits if b]
                if palette_bits:
                    parts.append("Palette: " + ", ".join(palette_bits) + ".")
                break

        tex = str(look_bible.get("texture_lock_en") or "").strip()
        if tex:
            clean_tex = _strip_post_only_clauses(tex)
            if clean_tex and not _find_term_hits(clean_tex, list(HARD_SLOP_BUZZWORDS.keys())):
                parts.append(clean_tex.rstrip(".") + ".")

    # 2. Core shot action / blocking / dialogue prompt
    if "film" in shot:
        shot = flow_direction(shot)
    if "performance" in shot:
        shot = flow_shot(shot)
    body = str(shot.get("prompt") or "").strip()
    if body:
        parts.append(body)

    joined = " ".join(parts).strip()

    # 3. Clean native audio & zero-text guards (appended only if not already present)
    guards: list[str] = []
    if suppress_bgm and not BGM_SUPPRESS_RE.search(joined):
        guards.append("No background music or score.")
    if suppress_text and not TEXT_SUPPRESS_RE.search(joined):
        guards.append("No on-screen text, captions, subtitles, or watermarks.")
    if guards:
        joined = (joined + " " + " ".join(guards)).strip()

    return joined


def _lint_subtitles(
    cues: list[tuple[float, float, str, str]],
    *,
    aspect_ratio: str,
    cfg: dict[str, Any],
    issues: list[dict[str, str]],
) -> dict[str, Any]:
    """Validate cue ordering, overlap, CPS reading speed, and line length."""
    max_cps_observed = 0.0
    max_line_chars = 0
    is_vertical = aspect_ratio in ("9:16", "4:5")
    max_cjk_line = 16 if is_vertical else 24
    max_latin_line = 30 if is_vertical else 44

    # Group by target scope for overlap checking (each timeline/edit clip separately)
    by_scope: dict[str, list[tuple[float, float, str]]] = {}
    for start, end, text, scope in cues:
        by_scope.setdefault(scope, []).append((start, end, text))

    for scope, scoped in by_scope.items():
        prev_end = -1.0
        for idx, (a, b, line) in enumerate(scoped, 1):
            clean_line = str(line or "").replace("\r", "").strip()
            if not clean_line:
                issues.append(_issue(
                    "FLOW_SUB_EMPTY", "ERROR", scope,
                    f"Subtitle cue #{idx} is empty.",
                    "Remove empty cues or populate spoken dialogue text.",
                ))
                continue
            if not (math.isfinite(a) and math.isfinite(b) and b > a):
                issues.append(_issue(
                    "FLOW_SUB_INVALID_RANGE", "ERROR", scope,
                    f"Subtitle cue #{idx} has invalid timing [{a}, {b}]: {clean_line!r}.",
                    "Ensure start < end and both lie inside the clip bounds.",
                ))
                continue
            if prev_end > a + 1e-6:
                issues.append(_issue(
                    "FLOW_SUB_OVERLAP", "ERROR", scope,
                    f"Subtitle cue #{idx} ({a:.2f}s) overlaps previous cue ending at {prev_end:.2f}s: {clean_line!r}.",
                    "Adjust cue timestamps so consecutive subtitles never overlap.",
                ))
            prev_end = max(prev_end, b)

            dur = b - a
            chars = _effective_char_count(clean_line)
            cps = chars / dur if dur > 0 else 999.0
            max_cps_observed = max(max_cps_observed, cps)
            if cps > float(cfg["max_cps_error"]):
                issues.append(_issue(
                    "FLOW_SUB_CPS_EXCEEDED", "ERROR", scope,
                    f"Subtitle cue #{idx} reading speed is {cps:.1f} chars/s (> {cfg['max_cps_error']:.0f} chars/s limit): {clean_line!r}.",
                    "Shorten subtitle wording or widen cue display duration to <= 18 chars/s.",
                ))
            elif cps > float(cfg["max_cps_warn"]):
                issues.append(_issue(
                    "FLOW_SUB_CPS_FAST", "WARN", scope,
                    f"Subtitle cue #{idx} reading speed is {cps:.1f} chars/s (> {cfg['max_cps_warn']:.0f} chars/s recommended): {clean_line!r}.",
                    "Consider tightening text or adding 0.2s reading pad.",
                ))

            for subline in clean_line.split("\n"):
                subline = subline.strip()
                cjk_n = len(_HAN.findall(subline))
                line_len = len(subline)
                max_line_chars = max(max_line_chars, line_len)
                if cjk_n >= line_len * 0.4:
                    if line_len > max_cjk_line:
                        issues.append(_issue(
                            "FLOW_SUB_LINE_TOO_LONG", "WARN", scope,
                            f"Subtitle line has {line_len} CJK chars (> {max_cjk_line} for {aspect_ratio}): {subline!r}.",
                            f"Split into shorter cues <= {max_cjk_line} chars per line for clean mobile/cinema framing.",
                        ))
                elif line_len > max_latin_line:
                    issues.append(_issue(
                        "FLOW_SUB_LINE_TOO_LONG", "WARN", scope,
                        f"Subtitle line has {line_len} chars (> {max_latin_line} for {aspect_ratio}): {subline!r}.",
                        f"Wrap or split cue to <= {max_latin_line} chars per line.",
                    ))

    return {
        "cue_count": len(cues),
        "max_cps": round(max_cps_observed, 2),
        "max_line_chars": max_line_chars,
    }


def _lint_look_bible(look_bible: dict[str, Any], target: str, issues: list[dict[str, str]]) -> None:
    opt = look_bible.get("optical_profile")
    if not isinstance(opt, dict):
        issues.append(_issue(
            "FLOW_LOOK_BIBLE_NO_OPTICS", "ERROR", target,
            "look_bible.json is missing optical_profile.",
            "Define delivery_aspect_ratio, lens_family, focal_lengths_mm, and highlight_rolloff.",
        ))
    else:
        if not opt.get("focal_lengths_mm"):
            issues.append(_issue(
                "FLOW_LOOK_BIBLE_NO_FOCALS", "WARN", target,
                "look_bible.optical_profile lacks focal_lengths_mm.",
                "Lock a lens focal length family (e.g. [35, 50, 85]).",
            ))

    light = look_bible.get("lighting_rules")
    if not isinstance(light, dict) or not light.get("motivated_sources"):
        issues.append(_issue(
            "FLOW_LOOK_BIBLE_NO_LIGHTING", "ERROR", target,
            "look_bible.json is missing motivated lighting_rules.motivated_sources.",
            "Specify physical motivated light sources, Kelvin, key-to-fill ratio, and negative fill.",
        ))
    elif not light.get("negative_fill_policy"):
        issues.append(_issue(
            "FLOW_LOOK_BIBLE_NO_NEG_FILL", "WARN", target,
            "look_bible.lighting_rules lacks negative_fill_policy.",
            "Declare shadow-side negative fill to prevent flat AI illumination.",
        ))

    script = look_bible.get("color_script")
    if not isinstance(script, list) or not script:
        issues.append(_issue(
            "FLOW_LOOK_BIBLE_NO_COLOR_SCRIPT", "WARN", target,
            "look_bible.json is missing act-level 60-30-10 color_script.",
            "Define act color_script entries with dominant_60, secondary_30, accent_10.",
        ))
    else:
        for idx, act in enumerate(script):
            if not isinstance(act, dict):
                continue
            for lock_hex in act.get("brand_color_lock") or []:
                if not isinstance(lock_hex, str) or not _HEX_COLOR.match(lock_hex):
                    issues.append(_issue(
                        "FLOW_BRAND_HEX_INVALID", "ERROR", f"{target}:act{idx+1}",
                        f"Invalid brand_color_lock HEX value: {lock_hex!r}.",
                        "Use #RRGGBB hex colors (e.g. #1A2B3C).",
                    ))

    for lock_hex in look_bible.get("brand_color_lock") or []:
        if not isinstance(lock_hex, str) or not _HEX_COLOR.match(lock_hex):
            issues.append(_issue(
                "FLOW_BRAND_HEX_INVALID", "ERROR", target,
                f"Invalid top-level brand_color_lock HEX value: {lock_hex!r}.",
                "Use #RRGGBB hex colors.",
            ))

    post_dp = look_bible.get("post_display_prep")
    if isinstance(post_dp, dict) and post_dp.get("allow_unsharp_mask") is True:
        issues.append(_issue(
            "FLOW_UNSHARP_FORBIDDEN", "ERROR", target,
            "look_bible.post_display_prep sets allow_unsharp_mask=true, which amplifies AI ringing and plastic skin.",
            "Set allow_unsharp_mask=false and use 12-bit optical display prep instead.",
        ))


def _lint_client_brief(
    brief: dict[str, Any],
    aspect_ratio: str,
    target: str,
    issues: list[dict[str, str]],
) -> tuple[list[str], float | None]:
    forbidden: list[str] = []
    for key in ("brand_palette_hex", "brand_colors"):
        vals = brief.get(key)
        if isinstance(vals, list):
            for hx in vals:
                if not isinstance(hx, str) or not _HEX_COLOR.match(hx):
                    issues.append(_issue(
                        "FLOW_BRIEF_HEX_INVALID", "ERROR", target,
                        f"Client brief {key} contains invalid HEX color: {hx!r}.",
                        "Use #RRGGBB hex values.",
                    ))
    terms = brief.get("forbidden_terms") or brief.get("forbidden_buzzwords") or []
    if isinstance(terms, list):
        forbidden = [str(t).strip() for t in terms if str(t).strip()]

    skus = brief.get("delivery_skus")
    if isinstance(skus, list) and skus:
        sku_ratios = {
            str(s.get("aspect_ratio") or s.get("ratio")).strip()
            for s in skus
            if isinstance(s, dict) and (s.get("aspect_ratio") or s.get("ratio"))
        }
        if sku_ratios and aspect_ratio not in sku_ratios:
            issues.append(_issue(
                "FLOW_BRIEF_ASPECT_MISMATCH", "WARN", target,
                f"Workflow aspect ratio {aspect_ratio} is not listed in client_brief.delivery_skus ({sorted(sku_ratios)}).",
                "Align workflow master aspect ratio or configure multi-aspect delivery export.",
            ))

    cap = brief.get("budget_cap_credits")
    cap_val: float | None = None
    if cap is not None:
        if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
            issues.append(_issue(
                "FLOW_BUDGET_CAP_INVALID", "ERROR", target,
                f"Invalid budget_cap_credits in client brief: {cap!r}.",
                "Provide a positive numeric credit budget cap.",
            ))
        else:
            cap_val = float(cap)
    return forbidden, cap_val


def _lint_timeline(
    timeline: dict[str, Any],
    *,
    aspect_ratio: str,
    cfg: dict[str, Any],
    issues: list[dict[str, str]],
) -> dict[str, Any]:
    clips = timeline.get("clips") or []
    fps = float(timeline.get("fps") or 24)
    total_frames = timeline.get("total_frames")
    tl_metrics: dict[str, Any] = {
        "clip_count": len(clips),
        "total_frames": total_frames,
    }

    if isinstance(clips, list) and clips:
        sum_frames = sum(int(c.get("frames", 0)) for c in clips if isinstance(c, dict))
        if isinstance(total_frames, int) and total_frames != sum_frames:
            issues.append(_issue(
                "FLOW_TIMELINE_FRAME_MISMATCH", "ERROR", "timeline",
                f"timeline.total_frames ({total_frames}) != sum(clip.frames) ({sum_frames}).",
                "Reconcile clip frame totals with total_frames.",
            ))

        # Check retiming / frame-drop risk & duration variety
        durations: list[float] = []
        retime_clips: list[str] = []
        cues: list[tuple[float, float, str, str]] = []
        offset_s = 0.0
        for idx, c in enumerate(clips, 1):
            if not isinstance(c, dict):
                continue
            frames = int(c.get("frames") or 0)
            dur_s = frames / fps if frames > 0 else 0.0
            durations.append(dur_s)
            if "in" in c and "out" in c and frames > 0:
                src_span = float(c["out"]) - float(c["in"])
                if src_span > 0:
                    speed = src_span * fps / frames
                    if abs(speed - 1.0) > 0.04:
                        retime_clips.append(f"clip#{idx} (x{speed:.2f})")
            for sub in c.get("subs") or []:
                if isinstance(sub, list) and len(sub) == 3:
                    a, b, line = sub
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        src_in = float(c.get("in", 0.0))
                        src_out = float(c.get("out", src_in + dur_s))
                        span = max(src_out - src_in, 1e-6)
                        ta = offset_s + (float(a) - src_in) * dur_s / span
                        tb = offset_s + (float(b) - src_in) * dur_s / span
                        cues.append((ta, tb, str(line), f"timeline:clip{idx:02d}"))
            offset_s += dur_s

        for sub in timeline.get("subs") or []:
            if isinstance(sub, list) and len(sub) == 3:
                a, b, line = sub
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    cues.append((float(a), float(b), str(line), "timeline:global"))

        if retime_clips:
            issues.append(_issue(
                "FLOW_TIMELINE_RETIME_JUDDER_RISK", "WARN", "timeline",
                f"{len(retime_clips)} clip(s) deviate >4% from native 1.0x speed ({', '.join(retime_clips[:4])}).",
                "Trim silence rather than stretching/squeezing dialogue, or use motion-compensated retiming.",
            ))

        if len(durations) >= 4:
            mean_d = statistics.mean(durations)
            cv = statistics.pstdev(durations) / mean_d if mean_d > 0 else 0.0
            tl_metrics["duration_cv"] = round(cv, 4)
            if cv < float(cfg["min_duration_cv"]):
                issues.append(_issue(
                    "FLOW_TIMELINE_UNIFORM_RHYTHM", "WARN", "timeline",
                    f"Timeline clip durations are overly uniform (CV={cv:.3f} < {cfg['min_duration_cv']:.2f}).",
                    "Vary cut lengths across establishing holds, narrative dialogue, and snap reaction beats.",
                ))

        if cues:
            tl_metrics["subtitles"] = _lint_subtitles(cues, aspect_ratio=aspect_ratio, cfg=cfg, issues=issues)

    # Commercial post-production & safe-zone check
    post = timeline.get("post") if isinstance(timeline.get("post"), dict) else {}
    tl_metrics["has_post_config"] = bool(post)
    if not post:
        issues.append(_issue(
            "FLOW_TIMELINE_NO_POST_CONFIG", "WARN", "timeline",
            "timeline.json has no 'post' block (missing BT.709 color match, 12-bit optical preset, LUFS audio profile, and safe-zone subtitle style).",
            "Add a 'post' config or run flow_omni_edit.py --profile pro for commercial cinema finishing.",
        ))

    # 9:16 bottom UI safe-zone check (Douyin/TikTok/Reels bottom ~22% overlay)
    has_any_subs = bool(timeline.get("subs")) or any(
        isinstance(c, dict) and c.get("subs") for c in clips
    )
    if aspect_ratio == "9:16" and has_any_subs:
        sub_style = post.get("subtitle_style")
        min_clear = float(cfg["min_9x16_bottom_clearance"])
        margin_v = post.get("subtitle_margin_v")
        play_res_y = float(post.get("subtitle_play_res_y") or 1440)
        clearance_ratio = post.get("subtitle_bottom_clearance")

        if isinstance(clearance_ratio, (int, float)):
            if float(clearance_ratio) < min_clear:
                issues.append(_issue(
                    "FLOW_SAFE_ZONE_BOTTOM_VIOLATION", "ERROR", "timeline",
                    f"9:16 subtitle bottom clearance {clearance_ratio:.1%} is below commercial platform safe zone ({min_clear:.0%}).",
                    "Set subtitle_style='douyin_safe_9x16' or raise bottom clearance >= 22% (MarginV >= 320 on 1440p).",
                ))
        elif isinstance(margin_v, (int, float)):
            ratio = float(margin_v) / max(play_res_y, 1.0)
            if ratio < min_clear:
                issues.append(_issue(
                    "FLOW_SAFE_ZONE_BOTTOM_VIOLATION", "ERROR", "timeline",
                    f"9:16 subtitle MarginV={margin_v}/{int(play_res_y)} ({ratio:.1%}) collides with bottom 22% mobile platform UI.",
                    "Raise MarginV >= 320 (on PlayResY=1440) or use subtitle_style='douyin_safe_9x16'.",
                ))
        elif sub_style == "legacy":
            issues.append(_issue(
                "FLOW_SAFE_ZONE_BOTTOM_VIOLATION", "ERROR", "timeline",
                "9:16 timeline uses 'legacy' subtitle style (MarginV=208/1440 = 14.4%), which collides with Douyin/Reels bottom UI.",
                "Switch post.subtitle_style to 'douyin_safe_9x16' (>= 22% bottom clearance).",
            ))
        elif not sub_style or str(sub_style) not in SAFE_SUBTITLE_STYLES_9X16:
            issues.append(_issue(
                "FLOW_SAFE_ZONE_STYLE_UNSPECIFIED", "WARN", "timeline",
                f"9:16 timeline with subtitles does not declare a mobile-safe subtitle style (got {sub_style!r}; default legacy MarginV is 14.4%).",
                "Set post.subtitle_style='douyin_safe_9x16' or run with --profile pro so subtitles clear the bottom 22% platform UI.",
            ))

    if isinstance(post, dict):
        if post.get("allow_unsharp_mask") is True or "unsharp" in str(post.get("video_filter") or "").casefold():
            issues.append(_issue(
                "FLOW_UNSHARP_FORBIDDEN", "ERROR", "timeline",
                "Timeline post config enables unsharp sharpening, which exaggerates AI edge ringing and plastic skin.",
                "Remove unsharp and use 12-bit optical display prep (film_display_prep.py).",
            ))

    return tl_metrics


def lint_flow_project(
    workflow: dict[str, Any] | None = None,
    *,
    timeline: dict[str, Any] | None = None,
    look_bible: dict[str, Any] | None = None,
    client_brief: dict[str, Any] | None = None,
    profile: str | None = None,
    budget_cap_credits: float | None = None,
    spent_credits: float | None = None,
) -> dict[str, Any]:
    """Run all commercial cinema & pre-flight checks on a Google Flow workflow/plan and/or timeline."""
    resolved_profile = (
        profile
        or (client_brief.get("narrative_profile") if isinstance(client_brief, dict) else None)
        or (look_bible.get("narrative_profile") if isinstance(look_bible, dict) else None)
        or (workflow.get("narrative_profile") if isinstance(workflow, dict) else None)
        or "strong_conflict_short"
    )
    if resolved_profile not in PROFILES:
        resolved_profile = "strong_conflict_short"
    cfg = PROFILES[resolved_profile]

    issues: list[dict[str, str]] = []
    project_name = (
        (workflow.get("name") if isinstance(workflow, dict) else None)
        or (look_bible.get("title") if isinstance(look_bible, dict) else None)
        or (client_brief.get("brand_name") if isinstance(client_brief, dict) else None)
        or "flow-project"
    )
    aspect_ratio = _aspect_from_workflow_or_timeline(workflow, timeline)

    # 1. Look Bible & Client Brief checks
    extra_forbidden: list[str] = []
    if look_bible is None:
        issues.append(_issue(
            "FLOW_LOOK_BIBLE_MISSING", "WARN", str(project_name),
            "No look_bible.json supplied (optical lens family, motivated lighting, key-to-fill, negative fill, 60-30-10 color script).",
            "Attach a Look Bible v1.0 / v1.1-commercial to lock visual coherence across independently generated Flow clips.",
        ))
    else:
        _lint_look_bible(look_bible, str(project_name), issues)
        for term in look_bible.get("forbidden_buzzwords") or []:
            if isinstance(term, str) and term.strip():
                extra_forbidden.append(term.strip())

    brief_cap: float | None = None
    if isinstance(client_brief, dict):
        brief_terms, brief_cap = _lint_client_brief(client_brief, aspect_ratio, str(project_name), issues)
        extra_forbidden.extend(brief_terms)

    effective_cap = budget_cap_credits
    if effective_cap is None and isinstance(workflow, dict) and workflow.get("budget_cap_credits") is not None:
        effective_cap = float(workflow["budget_cap_credits"])
    if effective_cap is None:
        effective_cap = brief_cap

    # 2. Workflow / Plan Shot Checks
    shots = _normalize_workflow_shots(workflow) if isinstance(workflow, dict) else []
    style_prefix = str((workflow or {}).get("style") or "").strip()
    default_model = str((workflow or {}).get("model") or "Omni 1.2 Flash")
    fps = float((workflow or {}).get("fps") or 24)

    # Check global style prefix for slop / post-only optical terms
    if style_prefix:
        style_slop = _find_term_hits(style_prefix, list(HARD_SLOP_BUZZWORDS.keys()))
        if style_slop:
            issues.append(_issue(
                "FLOW_SLOP_BUZZWORD", "ERROR" if cfg["slop_is_error"] else "WARN", f"{project_name}:style",
                f"Workflow global style contains AI-slop buzzword(s): {', '.join(style_slop)}.",
                " ".join(f"[{w}] {HARD_SLOP_BUZZWORDS[w]}" for w in style_slop[:3]),
            ))
        style_opt = _find_term_hits(style_prefix, list(POST_ONLY_OPTICAL_TERMS.keys()))
        if style_opt:
            issues.append(_issue(
                "FLOW_POST_ONLY_OPTICAL_IN_PROMPT", "ERROR", f"{project_name}:style",
                f"Workflow global style contains post-only optical term(s): {', '.join(style_opt)}.",
                " ".join(f"[{w}] {POST_ONLY_OPTICAL_TERMS[w]}" for w in style_opt[:3]),
            ))

    motions: list[str] = []
    per_shot_metrics: list[dict[str, Any]] = []
    wf_sub_cues: list[tuple[float, float, str, str]] = []
    edited_durations: list[float] = []
    dialogue_shots = 0
    non_dialogue_shots = 0
    total_estimated_credits = 0.0
    push_in_run = 0
    motion_run = 0
    prev_motion: str | None = None

    for idx, shot in enumerate(shots):
        sid = str(shot.get("id") or shot.get("shot_id") or f"S{idx+1:02d}")
        # A saved plan contains frozen prompts. Do not recompile them against a newer library.
        if isinstance((workflow or {}).get("shots"), list):
            try:
                shot = flow_direction(shot, workflow.get("film"))
            except ValueError as exc:
                issues.append(_issue("FLOW_FILM_INVALID", "ERROR", sid, str(exc),
                                     "Check the film card, story beat, opening, blocking and camera choices."))
            try:
                shot = flow_shot(shot, workflow.get("performance"))
            except ValueError as exc:
                issues.append(_issue("FLOW_PERFORMANCE_INVALID", "ERROR", sid, str(exc),
                                     "Check the performance card, dialogue quotes, turns and stress."))
        raw_prompt = str(shot.get("prompt") or "").strip()
        # Note: compiled plan.json already merges style into shot["prompt"]
        full_prompt = raw_prompt if (not style_prefix or style_prefix in raw_prompt) else f"{style_prefix} {raw_prompt}".strip()

        sec = shot.get("seconds")
        if type(sec) not in (int, float) or sec <= 0 or sec > 16:
            issues.append(_issue(
                "FLOW_DURATION_INVALID", "ERROR", sid,
                f"Shot duration {sec!r}s is invalid for Google Flow/Veo single-pass generation.",
                "Use standard Flow durations (4, 6, or 8 seconds).",
            ))
        elif sec not in (4, 6, 8):
            issues.append(_issue(
                "FLOW_DURATION_NONSTANDARD", "WARN", sid,
                f"Shot duration {sec}s is outside standard Google Flow/Veo durations (4 / 6 / 8s).",
                "Align generation duration to 4, 6, or 8s and trim exact edit duration in timeline.json.",
            ))

        # Veo 3.1 / Ingredients 8s cap & 3-ingredient hard cap
        ingredients = shot.get("ingredient_refs") or shot.get("ingredients") or []
        if isinstance(ingredients, list) and len(ingredients) > 3:
            issues.append(_issue(
                "FLOW_INGREDIENTS_OVER_LIMIT", "ERROR", sid,
                f"Shot declares {len(ingredients)} ingredient references (Google Flow hard limit is 3).",
                "Consolidate references to <= 3 homogenized ingredients (character, hero product, environment).",
            ))
        flow_mode = str(shot.get("flow_mode") or "").casefold()
        model_tier = str(shot.get("model_tier") or shot.get("model") or default_model).casefold()
        if (flow_mode == "ingredients" or "4k" in model_tier) and sec in (4, 6):
            issues.append(_issue(
                "FLOW_MODE_REQUIRES_8S", "WARN", sid,
                f"Shot uses {flow_mode or model_tier} with {sec}s; Flow Ingredients/4K modes typically require 8s.",
                "Verify page duration options or set seconds=8 and trim in edit.",
            ))

        # Anti-AI-slop check on shot prompt (excluding already-reported style prefix)
        shot_slop = _find_term_hits(raw_prompt, list(HARD_SLOP_BUZZWORDS.keys()))
        if shot_slop:
            issues.append(_issue(
                "FLOW_SLOP_BUZZWORD", "ERROR" if cfg["slop_is_error"] else "WARN", sid,
                f"Prompt contains AI-slop buzzword(s): {', '.join(shot_slop)}.",
                " ".join(f"[{w}] {HARD_SLOP_BUZZWORDS[w]}" for w in shot_slop[:3]),
            ))

        # Custom Look Bible / Client Brief forbidden terms
        if extra_forbidden:
            custom_hits = _find_term_hits(full_prompt, extra_forbidden)
            if custom_hits:
                issues.append(_issue(
                    "FLOW_BRIEF_FORBIDDEN_TERM", "ERROR", sid,
                    f"Prompt violates brief/look-bible forbidden term(s): {', '.join(custom_hits)}.",
                    "Rewrite prompt to remove client/look-bible forbidden vocabulary.",
                ))

        # Post-only optical terms ban
        post_opt_hits = _find_term_hits(raw_prompt, list(POST_ONLY_OPTICAL_TERMS.keys()))
        if post_opt_hits:
            issues.append(_issue(
                "FLOW_POST_ONLY_OPTICAL_IN_PROMPT", "ERROR", sid,
                f"Prompt bakes post-only optical/texture artifact(s): {', '.join(post_opt_hits)}.",
                " ".join(f"[{w}] {POST_ONLY_OPTICAL_TERMS[w]}" for w in post_opt_hits[:3]),
            ))

        # Camera axis physics (max 1 camera axis per uninterrupted clip)
        axes = _detect_camera_axes(raw_prompt)
        has_internal_cut = bool(re.search(r"\bCUT\b|硬切|切回|切到|切裴砚", raw_prompt))
        if len(axes) >= 2 and not has_internal_cut:
            sev = "ERROR" if len(axes) >= 3 or ({"orbit", "push_in"} <= set(axes)) or ({"pan", "push_in"} <= set(axes)) else "WARN"
            issues.append(_issue(
                "FLOW_MULTI_AXIS_CAMERA", sev, sid,
                f"Shot combines {len(axes)} camera movement axes ({', '.join(axes)}) in one clip.",
                "Restrict each Flow clip to at most 1 deliberate camera axis to avoid AI geometric warping.",
            ))

        motion = _primary_motion(axes, raw_prompt)
        motions.append(motion)
        if motion == "push_in":
            push_in_run += 1
            if push_in_run == int(cfg["max_consecutive_push_in"]) + 1:
                issues.append(_issue(
                    "FLOW_CONSECUTIVE_PUSH_IN", "ERROR", sid,
                    f"{push_in_run} consecutive push-in/dolly-in shots detected (max allowed: {cfg['max_consecutive_push_in']}).",
                    "Break push-in monotony with a locked tripod, reaction cut, or reverse angle.",
                ))
        else:
            push_in_run = 0

        if motion == prev_motion:
            motion_run += 1
        else:
            motion_run = 1
        prev_motion = motion
        if motion not in ("static_locked", "unspecified", "push_in") and motion_run == int(cfg["max_consecutive_motion"]) + 1:
            issues.append(_issue(
                "FLOW_CONSECUTIVE_MOTION", "WARN", sid,
                f"{motion_run} consecutive shots repeat camera motion '{motion}'.",
                "Vary camera framing/support across consecutive shots.",
            ))

        # Scale-lock vs push/pull conflict check
        scale_lock = re.search(
            r"\b(?:same|exact|constant|unchanged|fixed)\b[^.!?\n]{0,55}\b(?:scale|size)\b"
            r"|(?:保持|锁定).{0,10}(?:景别|主体大小|画面占比)",
            raw_prompt.casefold(),
        )
        if scale_lock and any(a in ("push_in", "pull_out", "crane") for a in axes):
            issues.append(_issue(
                "FLOW_SCALE_MOTION_CONFLICT", "WARN", sid,
                "Prompt locks subject scale/framing while requesting push/pull/crane camera motion.",
                "Lock character identity and lighting, and let framing evolve naturally with camera movement.",
            ))

        # Native audio & on-screen text hygiene
        if len(shots) >= 2 and not BGM_SUPPRESS_RE.search(full_prompt):
            issues.append(_issue(
                "FLOW_NO_BGM_GUARD_MISSING", "WARN", sid,
                "Multi-shot prompt lacks explicit music suppression (risks Flow/Veo baking inconsistent AI BGM into dialogue).",
                "Add 'No background music or score.' (or '无配乐') so BGM is mixed coherently in post.",
            ))
        if not TEXT_SUPPRESS_RE.search(full_prompt):
            issues.append(_issue(
                "FLOW_NO_TEXT_GUARD_MISSING", "WARN", sid,
                "Prompt lacks explicit on-screen text/caption suppression (risks hallucinated garbled text).",
                "Add 'No on-screen text, captions, subtitles, or watermarks.' (or '无字幕、无文字').",
            ))
        if not _has_any_token(full_prompt, AUDIO_SPEC_TOKENS):
            issues.append(_issue(
                "FLOW_AUDIO_SPEC_MISSING", "WARN", sid,
                "Prompt does not specify ambient soundscape, dialogue, or silence.",
                "Explicitly describe room tone/foley or 'No speech, ambient sound only' so native audio stays clean.",
            ))

        has_dlg = _shot_has_dialogue(shot, raw_prompt)
        if has_dlg:
            dialogue_shots += 1
            quoted = _extract_quoted_dialogue(raw_prompt)
            if len(quoted) >= 2 and not _has_any_token(raw_prompt, TURN_TAKING_TOKENS):
                issues.append(_issue(
                    "FLOW_CROSS_TALK_RISK", "WARN", sid,
                    f"Shot has {len(quoted)} quoted dialogue beats without explicit turn-taking / closed-mouth direction.",
                    "Specify who closes their mouth and when speakers alternate, or split into single-speaker shots.",
                ))
        else:
            non_dialogue_shots += 1

        # Collect planned edit durations and subtitles
        edits = shot.get("edits") or []
        shot_edit_frames = 0
        for e_idx, ed in enumerate(edits):
            if not isinstance(ed, dict):
                continue
            ef = int(ed.get("frames") or 0)
            shot_edit_frames += ef
            if ef > 0:
                edited_durations.append(ef / fps)
            for sub in ed.get("subs") or []:
                if isinstance(sub, list) and len(sub) == 3:
                    a, b, line = sub
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        wf_sub_cues.append((float(a), float(b), str(line), f"{sid}:edit{e_idx+1}"))

        est_c = _estimate_shot_credits(shot, default_model)
        total_estimated_credits += est_c
        per_shot_metrics.append({
            "id": sid,
            "seconds": sec,
            "edited_frames": shot_edit_frames,
            "has_dialogue": has_dlg,
            "camera_axes": axes,
            "motion": motion,
            "estimated_credits": est_c,
        })
        if shot.get("film_review"):
            per_shot_metrics[-1]["film_review"] = shot["film_review"]

    n_shots = len(shots)
    if n_shots >= 4:
        push_cnt = sum(1 for m in motions if m == "push_in")
        if (push_cnt / n_shots) > float(cfg["max_push_in_ratio"]):
            issues.append(_issue(
                "FLOW_PUSH_IN_ADDICTION", "WARN", str(project_name),
                f"{push_cnt}/{n_shots} ({push_cnt/n_shots:.0%}) shots use push-in (recommended <= {cfg['max_push_in_ratio']:.0%}).",
                "Use locked-off frames for setup/comedy and save push-ins for emotional turns.",
            ))
        if (non_dialogue_shots / n_shots) < float(cfg["min_non_dialogue_ratio"]):
            issues.append(_issue(
                "FLOW_LOW_BREATHING_SHOTS", "WARN", str(project_name),
                f"Non-dialogue breathing/reaction shots are {non_dialogue_shots}/{n_shots} ({non_dialogue_shots/n_shots:.0%}, target >= {cfg['min_non_dialogue_ratio']:.0%}).",
                "Insert silent reaction shots, object inserts, or action beats to avoid wall-to-wall talking heads.",
            ))

    duration_cv: float | None = None
    if len(edited_durations) >= 4:
        mean_ed = statistics.mean(edited_durations)
        duration_cv = statistics.pstdev(edited_durations) / mean_ed if mean_ed > 0 else 0.0
        if duration_cv < float(cfg["min_duration_cv"]):
            sev = "ERROR" if len(edited_durations) >= 6 and duration_cv == 0.0 else "WARN"
            issues.append(_issue(
                "FLOW_UNIFORM_DURATION", sev, str(project_name),
                f"Edited shot durations lack rhythmic variety (CV={duration_cv:.3f} < {cfg['min_duration_cv']:.2f}).",
                "Mix shorter snap beats (1.5–2.5s), medium narrative cuts, and held emotional beats.",
            ))

    wf_sub_metrics = _lint_subtitles(wf_sub_cues, aspect_ratio=aspect_ratio, cfg=cfg, issues=issues) if wf_sub_cues else {}

    # 3. Timeline Checks (if supplied)
    tl_metrics = _lint_timeline(timeline, aspect_ratio=aspect_ratio, cfg=cfg, issues=issues) if isinstance(timeline, dict) else {}

    # 4. Credit Budget Guard
    budget_metrics: dict[str, Any] = {
        "estimated_credits": round(total_estimated_credits, 2),
        "spent_credits": round(float(spent_credits), 2) if spent_credits is not None else None,
        "budget_cap_credits": round(float(effective_cap), 2) if effective_cap is not None else None,
    }
    if effective_cap is not None:
        check_val = max(total_estimated_credits, float(spent_credits or 0.0))
        if check_val > effective_cap:
            issues.append(_issue(
                "FLOW_BUDGET_CAP_EXCEEDED", "ERROR", str(project_name),
                f"Projected/spent credits ({check_val:g}) exceed budget_cap_credits ({effective_cap:g}).",
                "Trim shot durations, cut redundant shots, or raise client-approved budget_cap_credits.",
            ))
        elif check_val > effective_cap * 0.85:
            issues.append(_issue(
                "FLOW_BUDGET_NEAR_CAP", "WARN", str(project_name),
                f"Projected/spent credits ({check_val:g}) consume {check_val/effective_cap:.0%} of budget_cap_credits ({effective_cap:g}), leaving thin retake headroom.",
                "Reserve at least 15–25% credit headroom for Flow retakes.",
            ))

    errors = sum(1 for i in issues if i["severity"] == "ERROR")
    warns = sum(1 for i in issues if i["severity"] == "WARN")
    score = max(0, 100 - errors * 15 - warns * 4)

    return {
        "project": project_name,
        "profile": resolved_profile,
        "aspect_ratio": aspect_ratio,
        "shot_count": n_shots,
        "dialogue_shots": dialogue_shots,
        "non_dialogue_shots": non_dialogue_shots,
        "duration_cv": round(duration_cv, 4) if duration_cv is not None else None,
        "motion_breakdown": {m: motions.count(m) for m in sorted(set(motions))},
        "workflow_subtitles": wf_sub_metrics,
        "timeline_metrics": tl_metrics,
        "budget": budget_metrics,
        "passed": errors == 0,
        "cinema_craft_score": score,
        "error_count": errors,
        "warning_count": warns,
        "per_shot": per_shot_metrics,
        "issues": issues,
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Google Flow Commercial Cinema Lint — `{report['project']}`",
        "",
        f"- **Profile**: `{report['profile']}` | **Aspect**: `{report['aspect_ratio']}`",
        f"- **Status**: **{'PASS' if report['passed'] else 'FAIL'}** | **Score**: **{report['cinema_craft_score']} / 100** (`ERROR={report['error_count']}`, `WARN={report['warning_count']}`)",
        f"- **Shots**: `{report['shot_count']}` total (`{report['dialogue_shots']}` dialogue / `{report['non_dialogue_shots']}` non-dialogue breathing)",
        f"- **Motion Breakdown**: `{json.dumps(report['motion_breakdown'], ensure_ascii=False)}`",
        f"- **Budget**: `{json.dumps(report['budget'], ensure_ascii=False)}`",
    ]
    if report.get("duration_cv") is not None:
        lines.append(f"- **Edited Duration CV**: `{report['duration_cv']}`")
    if report.get("timeline_metrics"):
        lines.append(f"- **Timeline Metrics**: `{json.dumps(report['timeline_metrics'], ensure_ascii=False)}`")
    lines.extend(["", "## Issues", ""])
    if not report["issues"]:
        lines.append("No issues found. All commercial cinema pre-flight gates passed.")
    else:
        lines.append("| Severity | Code | Target | Message | Suggestion |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for item in report["issues"]:
            lines.append(
                f"| `{item['severity']}` | `{item['code']}` | `{item['target_id']}` | {item['message']} | {item['suggestion']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", "--plan", dest="workflow", type=Path, help="Path to Flow workflow JSON or plan.json")
    parser.add_argument("--timeline", type=Path, help="Optional path to timeline.json")
    parser.add_argument("--look-bible", type=Path, help="Optional path to look_bible.json")
    parser.add_argument("--brief", type=Path, help="Optional path to client_brief.json")
    parser.add_argument("--profile", choices=tuple(PROFILES.keys()), default=None)
    parser.add_argument("--budget-cap", type=float, default=None, help="Override credit budget cap")
    parser.add_argument("--spent-credits", type=float, default=None, help="Known spent credits for budget check")
    parser.add_argument("--json-out", type=Path, help="Write JSON report to path")
    parser.add_argument("--md-out", type=Path, help="Write Markdown report to path")
    args = parser.parse_args(argv)

    if args.workflow is None and args.timeline is None:
        parser.error("Specify at least one of --workflow/--plan or --timeline")

    wf = _read_structured(args.workflow.resolve(strict=True)) if args.workflow else None
    tl = _read_structured(args.timeline.resolve(strict=True)) if args.timeline else None
    lb = _read_structured(args.look_bible.resolve(strict=True)) if args.look_bible else None
    if lb is None and isinstance(wf, dict) and wf.get("look_bible"):
        lb_ref = wf["look_bible"]
        if isinstance(lb_ref, dict):
            lb = lb_ref
        elif isinstance(lb_ref, str) and args.workflow:
            cand = (args.workflow.resolve().parent / lb_ref).resolve()
            if cand.is_file():
                lb = _read_structured(cand)

    brief = _read_structured(args.brief.resolve(strict=True)) if args.brief else None
    if brief is None and isinstance(wf, dict) and wf.get("client_brief"):
        br_ref = wf["client_brief"]
        if isinstance(br_ref, dict):
            brief = br_ref
        elif isinstance(br_ref, str) and args.workflow:
            cand = (args.workflow.resolve().parent / br_ref).resolve()
            if cand.is_file():
                brief = _read_structured(cand)

    report = lint_flow_project(
        wf,
        timeline=tl,
        look_bible=lb,
        client_brief=brief,
        profile=args.profile,
        budget_cap_credits=args.budget_cap,
        spent_credits=args.spent_credits,
    )

    if args.json_out:
        out = args.json_out.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        out = args.md_out.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(format_markdown(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
