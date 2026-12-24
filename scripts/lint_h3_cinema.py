"""CPU-only cinematic craft & prompt-quality linter for MiniMax H3 projects.

Audits standalone H3 prompt packs (shots.json or *.txt), optional edit_plan.json,
and optional look_bible.json against optical/lighting specificity, anti-AI-slop
buzzwords, sequence rhythm monotony, dialogue economy, and Murch sound/edit rules.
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

from h3_preflight import shot_warnings
from dialogue_direction import h3_prompt
from film_school import h3_direction
from kb_workflow import h3_request


_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]")
_DIALOGUE_TAG = re.compile(r"<d>\s*\[[^\]]+\]\s*(.*?)\s*</d>", re.DOTALL)

HARD_SLOP_BUZZWORDS: dict[str, str] = {
    "masterpiece": "删除，改写为具体调度、焦段与微纹理描写。",
    "best quality": "删除，改写为材质与肤质微细节。",
    "8k": "删除，改用对焦平面与胶片细颗粒描写。",
    "4k": "删除，改用真实镜头光学与清晰对焦描写。",
    "ultra-detailed": "替换为具体可观察材质（织物纹理、自然光影层次、柔和焦外）。",
    "ultra-sharp": "替换为柔和胶片对焦描写（如 clear, natural focus），避免数码过锐与泥塑脸。",
    "ultra-crisp": "严禁在进 H3 VAE 前的提示词中写 ultra-crisp，极易触发高频砂纸噪点塌缩成泥塑脸。",
    "photorealistic": "删除泛词，改用平实镜头语体（如 live-action 65mm portrait, fine skin texture in clear focus）。",
    "cinematic lighting": "替换为具体光源位置、色温（如 2800K 钨丝灯）、光比（6:1）与负补光侧。",
    "dramatic lighting": "替换为具体对比光比（如 8:1 侧逆光）与阴影面吸光描述。",
    "epic": "替换为具体空间纵深、前景/中景/背景层次与焦段透视，避免泛形容词。",
    "hollywood style": "替换为明确画幅、球面/变形镜头族与色彩脚本。",
    "movie quality": "替换为机位载体（三脚架锁死/稳重手持）与胶片影调。",
    "beautiful bokeh": "替换为具体焦段光圈与背景实用光源的自然焦外散景。",
    "anime-style": "写实真人片中慎用动漫风格词，改用真实物理动作与实景声景张力。",
}

SOFT_BUZZWORDS = ("cinematic", "dramatic", "moody", "hilariously", "blazing")

CLAY_TRIGGER_PRE_VAE_TERMS = (
    "film grain",
    "authentic grain",
    "deep weathered wrinkles",
    "deep pores",
    "raindrops streaming down his",
    "raindrops streaming down her",
)

OPTICAL_TOKENS = ("mm", "lens", "prime", "anamorphic", "spherical", "tripod", "handheld", "dolly", "t2", "t4", "f/")
LIGHTING_TOKENS = ("tungsten", "practical", "negative fill", "key light", "rim light", "backlight", "sidelight", "key-to-fill", "2800k", "3200k", "5600k", "6500k", "shadow", "amber", "window", "streetlight", "twilight")
TEXTURE_TOKENS = ("fine skin texture", "natural skin", "weave", "wool", "cotton", "crease", "steam", "damp", "fabric", "stubble", "halation", "roll-off", "wet skin", "pore", "pores", "raindrop", "droplet")

PROFILES: dict[str, dict[str, float | int]] = {
    "strong_conflict_short": {
        "max_push_in_ratio": 0.45,
        "max_consecutive_motion": 2,
        "min_non_dialogue_ratio": 0.25,
        "min_duration_cv": 0.08,
        "max_han_recommended": 16,
        "max_han_error": 24,
    },
    "kishotenketsu_drama": {
        "max_push_in_ratio": 0.30,
        "max_consecutive_motion": 2,
        "min_non_dialogue_ratio": 0.35,
        "min_duration_cv": 0.10,
        "max_han_recommended": 16,
        "max_han_error": 22,
    },
    "visual_poem_essay": {
        "max_push_in_ratio": 0.40,
        "max_consecutive_motion": 2,
        "min_non_dialogue_ratio": 0.60,
        "min_duration_cv": 0.12,
        "max_han_recommended": 14,
        "max_han_error": 20,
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


def _is_valid_h3_frames(n: Any) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and 5 <= n <= 3600 and (n - 5) % 17 == 0


def _detect_motion(prompt_text: str) -> str:
    lowered = prompt_text.casefold()
    if any(k in lowered for k in ("push-in", "push in", "dolly-in", "dolly in", "dolly inward", "micro-push-in")):
        return "push_in"
    if any(k in lowered for k in ("pull-out", "pull out", "dolly-out", "dolly out", "dolly backward")):
        return "pull_out"
    if any(k in lowered for k in ("locked-off", "tripod", "completely steady framing", "locked camera")):
        return "static_locked"
    if "handheld" in lowered:
        return "handheld"
    if any(k in lowered for k in ("pan left", "pan right", "slow pan")):
        return "pan"
    if any(k in lowered for k in ("tilt up", "tilt down")):
        return "tilt"
    if "orbit" in lowered:
        return "orbit"
    return "unspecified"


def _has_any_token(text: str, tokens: tuple[str, ...]) -> bool:
    lowered = text.casefold()
    return any(tok in lowered for tok in tokens)


def _find_word_hits(text: str, words: list[str] | tuple[str, ...]) -> list[str]:
    lowered = text.casefold()
    hits: list[str] = []
    for word in words:
        pattern = r"(?<![a-z0-9])" + re.escape(word.casefold()) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            hits.append(word)
    return hits


def _load_shots_input(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8-sig"))
    prompt_text = path.read_text(encoding="utf-8-sig")
    tags = _DIALOGUE_TAG.findall(prompt_text)
    return {
        "project": path.stem,
        "resolution": {"frames": 124, "fps": 24},
        "shots": [{
            "id": path.stem,
            "dialogue": " ".join(tags),
            "has_dialogue": bool(tags),
            "prompt": prompt_text,
        }],
    }


def lint_h3_project(
    shots_data: dict[str, Any],
    edit_plan: dict[str, Any] | None = None,
    look_bible: dict[str, Any] | None = None,
    profile: str = "strong_conflict_short",
) -> dict[str, Any]:
    cfg = PROFILES.get(profile, PROFILES["strong_conflict_short"])
    issues: list[dict[str, str]] = []
    project_id = str(shots_data.get("project") or shots_data.get("project_id") or "h3-project")
    res = shots_data.get("resolution") or {}
    default_frames = res.get("frames", 124)
    fps = float(res.get("fps", 24) or 24)

    for key in ("pass1", "pass2"):
        dims = res.get(key)
        if isinstance(dims, list) and len(dims) == 2:
            if dims[0] % 32 != 0 or dims[1] % 32 != 0:
                issues.append(_issue(
                    "H3_RES_NOT_32_ALIGNED",
                    "ERROR",
                    project_id,
                    f"{key} 分辨率 {dims[0]}x{dims[1]} 不是 32 的整数倍。",
                    "调整为 32 的整数倍（如 960x544 -> 1440x832）。",
                ))

    if look_bible is None:
        issues.append(_issue(
            "H3_LOOK_BIBLE_MISSING",
            "WARN",
            project_id,
            "项目未提供独立的 look_bible.json（光学、光比、负补光与分幕色彩脚本）。",
            "新增 look_bible.json 锁定全片镜头族、光比、负补光与后期显影曲线。",
        ))

    shots = shots_data.get("shots") or []
    motions: list[str] = []
    shot_lengths: dict[str, int] = {}
    dialogue_shots = 0
    non_dialogue_shots = 0
    multi_music_in_prompt = 0
    motion_run = 0
    prev_motion = None
    per_shot_metrics: list[dict[str, Any]] = []

    for idx, shot in enumerate(shots):
        sid = str(shot.get("id") or shot.get("shot_id") or f"S{idx + 1:02d}")
        prompt = str(shot.get("prompt") or "")
        # Match build_graph's directive order. A lint pass needs no retrieval.
        try:
            prompt, _ = h3_request(prompt)
        except ValueError as exc:
            issues.append(_issue("H3_KNOWLEDGE_INVALID", "ERROR", sid, str(exc),
                                 "核对开头的 @knowledge 行和检索设置。"))
            prompt = re.sub(r"(?im)^[ \t]*@knowledge\b[^\r\n]*\r?\n?", "", prompt)
        film_sheet = None
        try:
            prompt, film_sheet = h3_direction(prompt)
        except ValueError as exc:
            issues.append(_issue("H3_FILM_INVALID", "ERROR", sid, str(exc),
                                 "核对首行 @film JSON、结构与节拍、开场、场面调度和镜头选择。"))
            # Rejected metadata must not be counted as dialogue or section tags.
            prompt = re.sub(r"(?im)^[ \t]*@film\b[^\r\n]*\r?\n?", "", prompt)
        try:
            prompt, _ = h3_prompt(prompt)
        except ValueError as exc:
            issues.append(_issue("H3_PERFORMANCE_INVALID", "ERROR", sid, str(exc),
                                 "核对表演卡、对白标签、轮次和重音。"))
        frames = shot.get("frames", default_frames)
        if not _is_valid_h3_frames(frames):
            issues.append(_issue(
                "H3_FRAME_GRID_INVALID",
                "ERROR",
                sid,
                f"帧数 {frames!r} 不满足 MiniMax H3 的 17k+5 网格或超出 5–3600。",
                "优先使用 124 / 141 / 158 等 17k+5 帧数。",
            ))
        else:
            shot_lengths[sid] = frames
            for code, message, suggestion in shot_warnings(prompt, frames):
                issues.append(_issue(code, "WARN", sid, message, suggestion))

        # Three-section H3 compliance
        for section in ("integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:"):
            if section not in prompt:
                issues.append(_issue(
                    "H3_SECTION_MISSING",
                    "ERROR",
                    sid,
                    f"提示词缺少 MiniMax H3 官方三段式标记 {section}",
                    "补齐 integrated_multimodal_description / overall_soundscape / non_diegetic_music 三段式结构。",
                ))

        # Check multi-shot non_diegetic_music leakage
        m_music = re.search(r"non_diegetic_music:\s*(.+)", prompt, flags=re.IGNORECASE)
        if len(shots) >= 3 and m_music:
            music_val = m_music.group(1).strip().casefold()
            if not (music_val.startswith("none") or music_val.startswith("n/a")):
                multi_music_in_prompt += 1

        # Dialogue tag & budget
        tags = _DIALOGUE_TAG.findall(prompt)
        dialogue_text = "".join(tags) if tags else str(shot.get("dialogue") or "")
        has_dialogue = bool(shot.get("has_dialogue", bool(dialogue_text.strip())))
        if has_dialogue and not tags:
            issues.append(_issue(
                "H3_DIALOGUE_TAG_MISSING",
                "ERROR",
                sid,
                "声明了 has_dialogue=true 但提示词中缺少 <d>[Chinese] ... </d> 标记。",
                "使用标准 <d>[Chinese] 台词 </d> 块锚定原生口型与语音。",
            ))
        han_count = len(_HAN.findall(dialogue_text))
        if has_dialogue:
            dialogue_shots += 1
            if han_count > int(cfg["max_han_error"]):
                issues.append(_issue(
                    "H3_DIALOGUE_OVERLONG",
                    "ERROR",
                    sid,
                    f"单镜中文台词达 {han_count} 字，严重挤压气口与表演余韵。",
                    f"拆镜或精简对白至 <= {int(cfg['max_han_recommended'])} 字。",
                ))
            elif han_count > int(cfg["max_han_recommended"]):
                issues.append(_issue(
                    "H3_DIALOGUE_TIGHT",
                    "WARN",
                    sid,
                    f"单镜中文台词为 {han_count} 字，略超过推荐 {int(cfg['max_han_recommended'])} 字上限。",
                    "删减直白冗余词，保留前后 0.4–0.8s 表演呼吸气口。",
                ))
        else:
            non_dialogue_shots += 1

        # Anti-AI-Slop buzzword & DP physical anchor checks
        hard_hits = _find_word_hits(prompt, list(HARD_SLOP_BUZZWORDS.keys()))
        if hard_hits:
            issues.append(_issue(
                "H3_SLOP_BUZZWORD",
                "WARN",
                sid,
                f"提示词包含高熵 AI 泛词：{', '.join(hard_hits)}。",
                " ".join(f"[{w}] {HARD_SLOP_BUZZWORDS[w]}" for w in hard_hits[:3]),
            ))
        clay_hits = _find_word_hits(prompt, list(CLAY_TRIGGER_PRE_VAE_TERMS))
        if clay_hits:
            issues.append(_issue(
                "H3_CLAY_TRIGGER_PRE_VAE",
                "WARN",
                sid,
                f"进 H3 VAE 前的提示词包含泥塑脸诱发词：{', '.join(clay_hits)}。",
                "实测证实首帧/视频前段写胶片颗粒、深皱纹或满脸大水珠会被 Video VAE 压成中频泥塑浮雕；请改用平实柔和的 fine skin texture 描写，把 35mm 颗粒留到出片后用 film_display_prep.py 叠加。",
            ))
        soft_hits = _find_word_hits(prompt, list(SOFT_BUZZWORDS))
        if len(soft_hits) >= 3:
            issues.append(_issue(
                "H3_ADJECTIVE_OVERLOAD",
                "WARN",
                sid,
                f"单镜堆砌过多泛情绪形容词（{', '.join(soft_hits)}），易拉偏模型向廉价戏剧/广告风。",
                "减少空泛形容词，改为具体光源方向、光比、负补光与微动作描写。",
            ))
        if not _has_any_token(prompt, OPTICAL_TOKENS):
            issues.append(_issue(
                "H3_OPTICS_MISSING",
                "WARN",
                sid,
                "提示词缺少明确焦段或摄影机载体锚点（如 35mm / 50mm / 85mm / tripod）。",
                "明确镜头焦段、景深与摄影机支撑方式。",
            ))
        if not _has_any_token(prompt, LIGHTING_TOKENS):
            issues.append(_issue(
                "H3_LIGHTING_MOTIVATION_WEAK",
                "WARN",
                sid,
                "提示词缺少具体物理光源、光比或阴影负补光描述。",
                "写明物理光源（如 2800K 钨丝摊灯 / 阴雨天光）、光比（6:1）与暗部负补光侧。",
            ))
        if not _has_any_token(prompt, TEXTURE_TOKENS):
            issues.append(_issue(
                "H3_TEXTURE_LOCK_WEAK",
                "WARN",
                sid,
                "提示词缺少真实表面微纹理锚点（毛孔、湿发、织物折痕、蒸汽、胶片高光滚降）。",
                "注入 Look Bible 统一微纹理锁定句，消除 AI 磨皮塑料感。",
            ))

        motion = _detect_motion(prompt)
        motions.append(motion)
        if motion == prev_motion:
            motion_run += 1
        else:
            motion_run = 1
        prev_motion = motion
        if motion not in {"static_locked", "unspecified"} and motion_run == int(cfg["max_consecutive_motion"]) + 1:
            issues.append(_issue(
                "H3_CONSECUTIVE_MOTION",
                "WARN",
                sid,
                f"连续 {motion_run} 个镜头使用同类运镜 {motion}。",
                "改用三脚架锁死（static_locked）或切换机位构图，打破推镜疲劳。",
            ))

        per_shot_metrics.append({
            "id": sid,
            "frames": frames,
            "duration_s": round(frames / fps, 2) if isinstance(frames, int) else None,
            "has_dialogue": has_dialogue,
            "han_count": han_count,
            "motion": motion,
            "hard_slop_hits": hard_hits,
            "soft_buzzword_count": len(soft_hits),
        })
        if film_sheet:
            per_shot_metrics[-1]["film_review"] = film_sheet

    n_shots = len(shots)
    if n_shots >= 4:
        push_cnt = sum(1 for m in motions if m == "push_in")
        if (push_cnt / n_shots) > float(cfg["max_push_in_ratio"]):
            issues.append(_issue(
                "H3_PUSH_IN_ADDICTION",
                "WARN",
                project_id,
                f"全片 {push_cnt}/{n_shots}（{push_cnt / n_shots:.0%}）个镜头都在 push-in 推近，超出建议上限 {float(cfg['max_push_in_ratio']):.0%}。",
                "把铺垫与冷幽默镜头改为锁死机位，保留推轨给真正的情感拐点。",
            ))

        if (non_dialogue_shots / n_shots) < float(cfg["min_non_dialogue_ratio"]):
            issues.append(_issue(
                "H3_LOW_BREATHING_SHOTS",
                "WARN",
                project_id,
                f"无台词呼吸/反应/空镜仅 {non_dialogue_shots}/{n_shots}（{non_dialogue_shots / n_shots:.0%}），全片偏“镜镜满嘴台词”。",
                "增加道具特写、听者沉默反应镜或动作推进空镜，使非对白镜占比 >= 25%–35%。",
            ))

    if len(shots) >= 3 and multi_music_in_prompt > 0:
        issues.append(_issue(
            "H3_IN_PROMPT_MUSIC_FRAGMENTATION",
            "WARN",
            project_id,
            f"多镜项目中有 {multi_music_in_prompt} 个镜头在提示词内请求了 non_diegetic_music，易导致切镜后配乐断裂冲突。",
            "多镜项目在 H3 提示词内统一设 non_diegetic_music: None，交由后期统一混音与 J/L-Cut 调度。",
        ))

    # Optional edit_plan.json audit (Murch editing + Yedlin display prep)
    edit_metrics: dict[str, Any] = {}
    if isinstance(edit_plan, dict):
        ep_shots = edit_plan.get("shots") or {}
        if isinstance(ep_shots, dict) and ep_shots:
            trimmed_durs: list[float] = []
            has_jl = False
            has_room_tone = bool(edit_plan.get("room_tone") or edit_plan.get("audio_bed"))
            has_display_prep = bool(edit_plan.get("display_prep") or edit_plan.get("film_grade"))
            for sid, scfg in ep_shots.items():
                if not isinstance(scfg, dict):
                    continue
                f0 = int(scfg.get("first_frame", 0))
                f1 = int(scfg.get("stop_frame", shot_lengths.get(sid, default_frames)))
                hold = int(scfg.get("hold_tail_frames", 0))
                if f1 > f0:
                    trimmed_durs.append((f1 - f0 + hold) / fps)
                if scfg.get("j_cut_s") or scfg.get("l_cut_s") or scfg.get("audio_prelap_s"):
                    has_jl = True
                vf = str(scfg.get("video_filter") or "")
                if "unsharp" in vf.casefold():
                    issues.append(_issue(
                        "EDIT_UNSHARP_PLASTIC_EDGE",
                        "WARN",
                        str(sid),
                        f"剪辑表对 {sid} 启用了 unsharp 锐化滤镜，易放大 AI 边缘振铃与塑料肤质。",
                        "移除粗暴 unsharp，改用统一胶片高光滚降曲线与轻度亮度颗粒。",
                    ))
            if len(trimmed_durs) >= 5:
                mean_ed = statistics.mean(trimmed_durs)
                cv_ed = statistics.pstdev(trimmed_durs) / mean_ed if mean_ed > 0 else 0.0
                edit_metrics["trimmed_durations_s"] = [round(d, 2) for d in trimmed_durs]
                edit_metrics["duration_cv"] = round(cv_ed, 4)
                if cv_ed < float(cfg["min_duration_cv"]):
                    issues.append(_issue(
                        "EDIT_UNIFORM_CUT_RHYTHM",
                        "WARN",
                        project_id,
                        f"剪辑表全片 {len(trimmed_durs)} 镜成片镜长几乎等长（CV={cv_ed:.3f} < {float(cfg['min_duration_cv']):.2f}），缺少快慢节奏呼吸对比。",
                        "收紧铺垫与反应动作切点（Cut on Action），保留情绪/冷幽默定格镜，拉开镜长级差。",
                    ))
            if not has_jl:
                issues.append(_issue(
                    "EDIT_NO_JL_CUT_OVERLAP",
                    "WARN",
                    project_id,
                    "剪辑表缺少 J-Cut / L-Cut 声画错位重叠参数，全部为音画同点硬切。",
                    "在空间转场或高潮切点加入 0.25–0.75s 声先画后（J-Cut）或声留画换（L-Cut）。",
                ))
            if not has_room_tone:
                issues.append(_issue(
                    "EDIT_NO_CONTINUOUS_ROOM_TONE",
                    "WARN",
                    project_id,
                    "剪辑表未配置连续环境底噪垫底轨（room_tone / audio_bed），跨镜环境声易生硬跳变。",
                    "提取同空间干净环境音铺作连续底噪轨，粘合相邻室外/室内镜头。",
                ))
            if not has_display_prep:
                issues.append(_issue(
                    "EDIT_NO_DISPLAY_PREP",
                    "WARN",
                    project_id,
                    "剪辑表缺少统一胶片显影层（display_prep：高光滚降、黑位对齐、细颗粒）。",
                    "加入统一 Yedlin 风格显影参数，拉齐跨镜影调并消除 AI 磨皮光滑感。",
                ))

        split = edit_plan.get("s07_composite")
        if isinstance(split, dict) and not (str(split.get("left_eq", "")).strip() or str(split.get("right_eq", "")).strip()):
            issues.append(_issue(
                "EDIT_SPLIT_SCREEN_UNMATCHED_COLOR",
                "WARN",
                "S07",
                "双屏同框配置 left_eq / right_eq 均为空，左右画面黑位与色温未做色彩匹配。",
                "对齐双屏左右半幅的对比度、黑位与冷暖肤色偏移，使分屏呈现同一摄影机质感。",
            ))

    errors = sum(1 for i in issues if i["severity"] == "ERROR")
    warns = sum(1 for i in issues if i["severity"] == "WARN")
    score = max(0, 100 - errors * 12 - warns * 4)

    return {
        "project": project_id,
        "profile": profile,
        "shot_count": n_shots,
        "dialogue_shots": dialogue_shots,
        "non_dialogue_shots": non_dialogue_shots,
        "motion_breakdown": {m: motions.count(m) for m in sorted(set(motions))},
        "passed": errors == 0,
        "cinema_craft_score": score,
        "error_count": errors,
        "warning_count": warns,
        "per_shot": per_shot_metrics,
        "edit_metrics": edit_metrics,
        "issues": issues,
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# H3 电影品味审校报告 — `{report['project']}`",
        "",
        f"- **体裁模式**：`{report['profile']}`",
        f"- **综合品味评分**：**{report['cinema_craft_score']} / 100**（`ERROR={report['error_count']}`, `WARN={report['warning_count']}`）",
        f"- **镜头构成**：共 `{report['shot_count']}` 镜（有台词 `{report['dialogue_shots']}` 镜 / 无台词呼吸镜 `{report['non_dialogue_shots']}` 镜）",
        f"- **运镜分布**：`{json.dumps(report['motion_breakdown'], ensure_ascii=False)}`",
    ]
    if report.get("edit_metrics"):
        lines.append(f"- **剪辑时长统计**：`{json.dumps(report['edit_metrics'], ensure_ascii=False)}`")
    lines.extend(["", "## 检出问题清单", ""])
    if not report["issues"]:
        lines.append("无检出问题，全部电影品味门禁通过。")
    else:
        lines.append("| 级别 | 代码 | 目标 | 问题描述 | 改进建议 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for item in report["issues"]:
            lines.append(
                f"| `{item['severity']}` | `{item['code']}` | `{item['target_id']}` | {item['message']} | {item['suggestion']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint MiniMax H3 shots.json / prompt.txt and edit_plan.json for cinematic craft.")
    parser.add_argument("--shots", required=True, help="Path to shots.json or single H3 prompt .txt file")
    parser.add_argument("--edit-plan", default=None, help="Optional path to edit_plan.json")
    parser.add_argument("--look-bible", default=None, help="Optional path to look_bible.json")
    parser.add_argument("--profile", choices=tuple(PROFILES.keys()), default="strong_conflict_short")
    parser.add_argument("--json-out", default=None, help="Write JSON report to path")
    parser.add_argument("--md-out", default=None, help="Write Markdown report to path")
    args = parser.parse_args(argv)

    shots_data = _load_shots_input(Path(args.shots))
    edit_plan = json.loads(Path(args.edit_plan).read_text(encoding="utf-8-sig")) if args.edit_plan else None
    look_bible = json.loads(Path(args.look_bible).read_text(encoding="utf-8-sig")) if args.look_bible else None
    report = lint_h3_project(shots_data, edit_plan=edit_plan, look_bible=look_bible, profile=args.profile)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        out = Path(args.md_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(format_markdown(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
