"""P2.1 Packaging templates, dynamic Chinese line breaking, keyword highlights, shared graphics & auto cover.

Key invariants:
  - Clean master (`-clean.mp4`) and burned master (`.mp4`) share ALL non-subtitle graphics
    (title card, end card, corner badge, intro/chapter overlay, transitions).
  - Subtitles render ONLY on the burned master and ONLY inside valid cue windows.
  - Dynamic Chinese line wrapping avoids orphan punctuation and respects per-aspect char limits.
  - Auto cover picks the highest-quality frame (sharpness, face/eyeline, exposure, low blur)
    and renders a clean aspect-matched cover PNG with title typography avoiding the subject's face.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import laplace

import post_edit
from post_v2_media import (
    FPS,
    feature_dict,
    load_font,
    write_json,
)

# Extended xfade transitions supported in V2 (all native FFmpeg 9.0.2 xfade types)
EXTENDED_TRANSITIONS: dict[str, str] = {
    "dissolve": "fade",
    "dip_to_black": "fadeblack",
    "fadewhite": "fadewhite",
    "wipeleft": "wipeleft",
    "wiperight": "wiperight",
    "smoothleft": "smoothleft",
    "smoothright": "smoothright",
}

GRAPHICS_TEMPLATES: dict[str, dict[str, Any]] = {
    "editorial_clean": {
        "subtitle_style_9x16": "douyin_safe_9x16",
        "subtitle_style_wide": "cinema_serif",
        "highlight_ass_bgr": "&H006AA4C9&",  # warm brass gold (BGR)
        "fade_in_ms": 70,
        "fade_out_ms": 70,
        "keyword_scale_pct": 106,
        "badge_bg": (18, 16, 15, 175),
        "badge_fg": (245, 240, 230, 255),
        "badge_accent": (201, 164, 106, 255),
        "cover_font_style": "serif",
        "cover_accent_hex": "#C9A46A",
        "cover_text_hex": "#F7F3EA",
    },
    "cinema_minimal": {
        "subtitle_style_9x16": "cinema_serif",
        "subtitle_style_wide": "cinema_serif",
        "highlight_ass_bgr": "&H0088B8D8&",
        "fade_in_ms": 90,
        "fade_out_ms": 90,
        "keyword_scale_pct": 103,
        "badge_bg": (12, 12, 14, 155),
        "badge_fg": (240, 238, 232, 245),
        "badge_accent": (180, 170, 150, 235),
        "cover_font_style": "serif",
        "cover_accent_hex": "#B8AE9A",
        "cover_text_hex": "#F4F2EC",
    },
    "commercial_bold": {
        "subtitle_style_9x16": "douyin_safe_9x16",
        "subtitle_style_wide": "commercial_sans",
        "highlight_ass_bgr": "&H0045C8FF&",  # punchy amber-gold
        "fade_in_ms": 55,
        "fade_out_ms": 55,
        "keyword_scale_pct": 110,
        "badge_bg": (15, 20, 28, 195),
        "badge_fg": (255, 255, 255, 255),
        "badge_accent": (255, 200, 69, 255),
        "cover_font_style": "sans",
        "cover_accent_hex": "#FFC845",
        "cover_text_hex": "#FFFFFF",
    },
    "vertical_kinetic": {
        "subtitle_style_9x16": "douyin_safe_9x16",
        "subtitle_style_wide": "commercial_sans",
        "highlight_ass_bgr": "&H0054D1FF&",
        "fade_in_ms": 45,
        "fade_out_ms": 45,
        "keyword_scale_pct": 112,
        "badge_bg": (20, 18, 24, 190),
        "badge_fg": (255, 252, 245, 255),
        "badge_accent": (255, 209, 84, 255),
        "cover_font_style": "sans",
        "cover_accent_hex": "#FFD154",
        "cover_text_hex": "#FFFDF8",
    },
}

_NO_LINE_START = set("，。！？；：、）》」』”’,.!?;:)]}")
_SOFT_BREAK_AFTER = set("，。！？；：、 ")


def max_chars_for_aspect(aspect_ratio: str) -> int:
    return {
        "9:16": 14,
        "4:5": 16,
        "1:1": 16,
        "16:9": 22,
        "2.39:1": 24,
    }.get(str(aspect_ratio), 18)


def wrap_chinese_caption(text: str, max_chars: int = 16) -> str:
    """Wrap Chinese/mixed subtitle text cleanly without orphan punctuation or split English tokens."""
    clean = re.sub(r"\s+", " ", str(text or "").replace("\r", "").strip())
    if not clean:
        return ""
    if "\n" in clean:
        return "\n".join(wrap_chinese_caption(part, max_chars) for part in clean.splitlines() if part.strip())
    if len(clean) <= max_chars:
        return clean

    # Tokenize keeping English/number words intact while CJK chars remain single tokens
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9._+-]*|.", clean)
    if len(clean) <= max_chars * 2:
        # Balanced two-line split preferring Chinese punctuation near the middle
        mid = len(clean) // 2
        best_pos = None
        best_cost = 1e9
        pos = 0
        for tok in tokens[:-1]:
            pos += len(tok)
            if pos < 4 or pos > len(clean) - 3:
                continue
            if clean[pos] in _NO_LINE_START:
                continue
            left_len, right_len = pos, len(clean) - pos
            if left_len > max_chars + 2 or right_len > max_chars + 2:
                continue
            punct_bonus = -6.0 if clean[pos - 1] in _SOFT_BREAK_AFTER else 0.0
            cost = abs(left_len - right_len) + punct_bonus
            if cost < best_cost:
                best_cost = cost
                best_pos = pos
        if best_pos is not None:
            left = clean[:best_pos].rstrip()
            right = clean[best_pos:].lstrip()
            if left and right:
                return f"{left}\n{right}"

    # Greedy punctuation-safe multi-line fallback
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        if cur and len(cur) + len(tok) > max_chars and tok not in _NO_LINE_START:
            lines.append(cur.rstrip())
            cur = tok.lstrip()
        else:
            cur += tok
    if cur:
        lines.append(cur.rstrip())
    return "\n".join(lines)


def _extract_auto_keywords(text: str) -> list[str]:
    """Conservative keyword extractor: quoted terms or salient numeric phrases."""
    kws: list[str] = []
    for m in re.finditer(r"[「『“\"]([^「『“”\"」』]{1,8})[」』”\"]", text):
        kws.append(m.group(1))
    for m in re.finditer(r"\d+(?:\.\d+)?[%万亿千百倍度秒分小时元]?", text):
        if len(m.group(0)) >= 2:
            kws.append(m.group(0))
    return list(dict.fromkeys(kws))


def _apply_ass_keyword_highlight(
    wrapped_text: str,
    keywords: list[str],
    *,
    highlight_bgr: str,
    scale_pct: int,
    fade_in_ms: int,
    fade_out_ms: int,
) -> str:
    safe = wrapped_text.replace("{", "｛").replace("}", "｝")
    styled = safe
    ordered_kws = sorted({str(k).strip() for k in keywords if str(k).strip()}, key=len, reverse=True)
    if ordered_kws:
        pat = re.compile("|".join(re.escape(k) for k in ordered_kws))
        tag_open = f"{{\\c{highlight_bgr}\\b1\\fscx{scale_pct}\\fscy{scale_pct}}}"
        tag_close = "{\\r}"
        styled = pat.sub(lambda m: f"{tag_open}{m.group(0)}{tag_close}", styled)
    styled = styled.replace("\n", "\\N")
    if fade_in_ms > 0 or fade_out_ms > 0:
        styled = f"{{\\fad({int(fade_in_ms)},{int(fade_out_ms)})}}{styled}"
    return styled


def build_v2_captions(
    cues: list[tuple[int, int, str, str]],
    total_frames: int,
    *,
    aspect_ratio: str,
    letterbox_bar_px: int = 0,
    out_height: int | None = None,
    graphics_cfg: dict[str, Any] | None = None,
    subtitle_style_override: str | None = None,
    font_override: str | None = None,
) -> dict[str, Any]:
    """Generate clean SRT + dynamically wrapped & keyword-highlighted ASS respecting safe zones."""
    g_cfg = graphics_cfg or {}
    tpl_name = str(g_cfg.get("template", "editorial_clean"))
    tpl = GRAPHICS_TEMPLATES.get(tpl_name, GRAPHICS_TEMPLATES["editorial_clean"])
    sub_style = subtitle_style_override or (
        tpl["subtitle_style_9x16"] if aspect_ratio == "9:16" else tpl["subtitle_style_wide"]
    )
    if sub_style not in post_edit.SUPPORTED_SUBTITLE_STYLES:
        sub_style = "douyin_safe_9x16" if aspect_ratio == "9:16" else "commercial_sans"

    header = post_edit.build_ass_header(
        style=sub_style,
        aspect_ratio=aspect_ratio,
        letterbox_bar_px=letterbox_bar_px,
        out_height=out_height,
        font_override=font_override or g_cfg.get("subtitle_font"),
    )

    max_chars = int(g_cfg.get("max_chars_per_line") or max_chars_for_aspect(aspect_ratio))
    global_keywords = list(g_cfg.get("keywords") or [])
    auto_kw = bool(g_cfg.get("auto_keywords", True))
    hi_bgr = str(g_cfg.get("highlight_ass_bgr") or tpl["highlight_ass_bgr"])
    scale_pct = int(g_cfg.get("keyword_scale_pct") or tpl["keyword_scale_pct"])
    fade_in_ms = int(g_cfg.get("fade_in_ms", tpl["fade_in_ms"]))
    fade_out_ms = int(g_cfg.get("fade_out_ms", tpl["fade_out_ms"]))

    srt_blocks: list[str] = []
    ass_lines: list[str] = [header]
    subtitles_ir: list[dict[str, Any]] = []
    prev_end = 0
    highlighted_count = 0

    normalized = []
    for raw in cues:
        if len(raw) == 4:
            a, b, line, spk = raw
        else:
            a, b, line = raw
            spk = ""
        normalized.append((int(a), int(b), str(line).replace("\r", "").strip(), str(spk or "")))

    for idx, (a, b, line, spk) in enumerate(sorted(normalized, key=lambda x: (x[0], x[1])), 1):
        if not line:
            continue
        a = max(prev_end, max(0, a))
        b = min(total_frames, b)
        if b <= a:
            continue
        prev_end = b
        wrapped = wrap_chinese_caption(line, max_chars=max_chars)
        kws = list(global_keywords)
        if auto_kw:
            kws.extend(_extract_auto_keywords(wrapped))
        has_kw = any(k in wrapped for k in kws if k)
        if has_kw:
            highlighted_count += 1
        ass_text = _apply_ass_keyword_highlight(
            wrapped,
            kws,
            highlight_bgr=hi_bgr,
            scale_pct=scale_pct,
            fade_in_ms=fade_in_ms,
            fade_out_ms=fade_out_ms,
        )
        srt_blocks.append(f"{idx}\n{post_edit.stamp(a)} --> {post_edit.stamp(b)}\n{wrapped}\n")
        safe_spk = spk.replace(",", " ").replace("\n", " ").strip()
        ass_lines.append(
            f"Dialogue: 0,{post_edit.stamp(a, True)},{post_edit.stamp(b, True)},Spoken,{safe_spk},0,0,0,,{ass_text}\n"
        )
        subtitles_ir.append({
            "index": idx,
            "start_s": round(a / FPS, 4),
            "end_s": round(b / FPS, 4),
            "text": wrapped,
            "speaker": spk,
        })

    ass_full = "".join(ass_lines)
    srt_full = "\n".join(srt_blocks)
    safe_zone = validate_subtitle_safe_zone(ass_full, subtitles_ir, aspect_ratio=aspect_ratio)
    return {
        "template": tpl_name,
        "subtitle_style": sub_style,
        "max_chars_per_line": max_chars,
        "cue_count": len(subtitles_ir),
        "highlighted_cue_count": highlighted_count,
        "srt": srt_full,
        "ass": ass_full,
        "subtitles": subtitles_ir,
        "safe_zone": safe_zone,
    }


def validate_subtitle_safe_zone(
    ass_text: str,
    subtitles_ir: list[dict[str, Any]],
    *,
    aspect_ratio: str,
) -> dict[str, Any]:
    """Independent per-variant static subtitle safe-zone, CPS, and overlap check."""
    play_y_m = re.search(r"PlayResY:\s*(\d+)", ass_text)
    play_y = int(play_y_m.group(1)) if play_y_m else (1440 if aspect_ratio == "9:16" else 1080)
    style_m = re.search(r"^Style:\s*Spoken,(.+)$", ass_text, re.M)
    margin_v = 0
    if style_m:
        parts = style_m.group(1).split(",")
        if len(parts) >= 21:
            try:
                margin_v = int(float(parts[20]))
            except ValueError:
                margin_v = 0
    clearance_pct = round((margin_v / float(max(1, play_y))) * 100.0, 2)

    errors: list[str] = []
    warnings: list[str] = []
    if aspect_ratio == "9:16":
        if clearance_pct < 18.0:
            errors.append(f"9:16 subtitle MarginV clearance {clearance_pct:.1f}% < 18%")
        elif clearance_pct < 21.0:
            warnings.append(f"9:16 subtitle MarginV clearance {clearance_pct:.1f}% < 21% recommended")
    else:
        if clearance_pct < 5.0:
            warnings.append(f"{aspect_ratio} subtitle MarginV clearance {clearance_pct:.1f}% < 5%")

    prev_end = -1.0
    max_cps = 0.0
    overlaps = 0
    for i, sub in enumerate(subtitles_ir, 1):
        s0, s1 = float(sub["start_s"]), float(sub["end_s"])
        txt = str(sub.get("text") or "").replace("\n", "").replace(" ", "")
        if s0 < prev_end - 1e-3:
            overlaps += 1
        prev_end = max(prev_end, s1)
        cps = len(txt) / max(1e-4, s1 - s0)
        max_cps = max(max_cps, cps)
        if cps > 24.0:
            errors.append(f"Subtitle #{i} CPS={cps:.1f} > 24")
        elif cps > 18.0:
            warnings.append(f"Subtitle #{i} CPS={cps:.1f} > 18")
    if overlaps:
        errors.append(f"Found {overlaps} overlapping subtitle cues")

    return {
        "ok": not errors,
        "aspect_ratio": aspect_ratio,
        "play_res_y": play_y,
        "margin_v": margin_v,
        "bottom_clearance_pct": clearance_pct,
        "max_cps": round(max_cps, 2),
        "overlaps": overlaps,
        "errors": errors,
        "warnings": warnings,
    }


def render_corner_badge_png(
    out_png: Path,
    width: int,
    height: int,
    spec: dict[str, Any],
    *,
    template_name: str = "editorial_clean",
) -> dict[str, Any]:
    """Render a persistent transparent full-frame corner badge RGBA PNG shared by clean & burned masters."""
    tpl = GRAPHICS_TEMPLATES.get(template_name, GRAPHICS_TEMPLATES["editorial_clean"])
    text = str(spec.get("text") or "").strip()
    if not text:
        raise ValueError("corner_badge requires nonempty 'text'")
    position = str(spec.get("position", "top_left")).lower()
    min_side = min(width, height)
    font_size = max(14, round(min_side * float(spec.get("font_scale", 0.026))))
    font = load_font(font_size, style="sans")

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x = max(12, round(font_size * 0.72))
    pad_y = max(6, round(font_size * 0.36))
    box_w = tw + pad_x * 2 + 8
    box_h = th + pad_y * 2

    # Keep inside safe margins (9:16 avoids top 14% platform chrome)
    mx = max(18, round(width * 0.045))
    my = max(18, round(height * (0.065 if height <= width else 0.145)))
    if position == "top_right":
        x0 = max(mx, width - mx - box_w)
        y0 = my
    elif position == "bottom_right":
        x0 = max(mx, width - mx - box_w)
        y0 = max(my, height - (round(height * 0.24) if height > width else my) - box_h)
    else:  # top_left
        x0 = mx
        y0 = my

    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=max(5, pad_y), fill=tpl["badge_bg"])
    # Left accent pill
    draw.rounded_rectangle([x0 + 4, y0 + 5, x0 + 8, y0 + box_h - 5], radius=2, fill=tpl["badge_accent"])
    draw.text((x0 + pad_x + 4 - bb[0], y0 + pad_y - bb[1]), text, font=font, fill=tpl["badge_fg"])

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {
        "kind": "corner_badge",
        "path": str(out_png.resolve()),
        "text": text,
        "position": position,
        "start_s": float(spec.get("start_s", 0.0)),
        "end_s": float(spec["end_s"]) if spec.get("end_s") is not None else None,
        "shared_with_clean": True,
    }


def render_intro_overlay_png(
    out_png: Path,
    width: int,
    height: int,
    spec: dict[str, Any],
    *,
    template_name: str = "editorial_clean",
) -> dict[str, Any]:
    """Render a persistent transparent intro/chapter lower-third graphic shared by clean & burned masters."""
    tpl = GRAPHICS_TEMPLATES.get(template_name, GRAPHICS_TEMPLATES["editorial_clean"])
    title = str(spec.get("title") or "").strip()
    subtitle = str(spec.get("subtitle") or "").strip()
    if not title:
        raise ValueError("intro_overlay requires nonempty 'title'")

    min_side = min(width, height)
    f_title = load_font(max(18, round(min_side * 0.040)), style=tpl["cover_font_style"])
    f_sub = load_font(max(13, round(min_side * 0.023)), style="sans")

    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bt = draw.textbbox((0, 0), title, font=f_title)
    tw, th = bt[2] - bt[0], bt[3] - bt[1]
    sw, sh = 0, 0
    if subtitle:
        bs = draw.textbbox((0, 0), subtitle, font=f_sub)
        sw, sh = bs[2] - bs[0], bs[3] - bs[1]

    pad_x = max(18, round(min_side * 0.028))
    pad_y = max(12, round(min_side * 0.018))
    gap = 6 if subtitle else 0
    box_w = max(tw, sw) + pad_x * 2 + 10
    box_h = th + sh + gap + pad_y * 2

    x0 = max(20, round(width * 0.055))
    # Place cleanly above subtitle safe band
    y0 = round(height * (0.60 if height > width else 0.72)) - box_h // 2
    y0 = max(24, min(height - box_h - 24, y0))

    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=8, fill=tpl["badge_bg"])
    draw.rectangle([x0 + 5, y0 + 8, x0 + 10, y0 + box_h - 8], fill=tpl["badge_accent"])
    draw.text((x0 + pad_x + 6 - bt[0], y0 + pad_y - bt[1]), title, font=f_title, fill=tpl["badge_fg"])
    if subtitle:
        bs = draw.textbbox((0, 0), subtitle, font=f_sub)
        draw.text((x0 + pad_x + 6 - bs[0], y0 + pad_y + th + gap - bs[1]), subtitle, font=f_sub, fill=tpl["badge_accent"])

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {
        "kind": "intro_overlay",
        "path": str(out_png.resolve()),
        "title": title,
        "subtitle": subtitle,
        "start_s": float(spec.get("start_s", 0.25)),
        "end_s": float(spec.get("end_s", 2.75)),
        "shared_with_clean": True,
    }


def prepare_shared_overlays(
    v2_cfg: dict[str, Any],
    *,
    width: int,
    height: int,
    media_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build persistent shared non-subtitle graphic overlay PNGs for one output variant."""
    g_cfg = feature_dict(v2_cfg, "graphics")
    if not g_cfg.get("enabled", True):
        return [], {"enabled": False, "skipped_reason": "disabled_by_config", "overlays": []}

    tpl_name = str(g_cfg.get("template", "editorial_clean"))
    overlays: list[dict[str, Any]] = []
    badge_spec = g_cfg.get("corner_badge")
    if isinstance(badge_spec, str) and badge_spec.strip():
        badge_spec = {"text": badge_spec.strip()}
    if isinstance(badge_spec, dict) and str(badge_spec.get("text") or "").strip():
        ov = render_corner_badge_png(
            media_dir / "shared_corner_badge.png", width, height, badge_spec, template_name=tpl_name
        )
        overlays.append(ov)

    intro_spec = g_cfg.get("intro_overlay")
    if isinstance(intro_spec, str) and intro_spec.strip():
        intro_spec = {"title": intro_spec.strip()}
    if isinstance(intro_spec, dict) and str(intro_spec.get("title") or "").strip():
        ov = render_intro_overlay_png(
            media_dir / "shared_intro_overlay.png", width, height, intro_spec, template_name=tpl_name
        )
        overlays.append(ov)

    return overlays, {
        "enabled": True,
        "template": tpl_name,
        "shared_with_clean": True,
        "overlays": overlays,
    }


def _score_cover_candidate(
    frame_rgb: np.ndarray,
    prev_rgb: np.ndarray | None,
    face_det: dict[str, Any] | None,
) -> dict[str, float]:
    """Score a candidate frame for cover selection: sharpness, exposure, contrast, face & stillness."""
    rgb = frame_rgb.astype(np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    med_y = float(np.median(luma))
    p95 = float(np.percentile(luma, 95))
    std_y = float(np.std(luma))
    hi_clip = float(np.mean(luma >= 0.96))
    blk = float(np.mean(luma <= 0.03))

    # Reject genuine near-black / flat slate frames, while keeping moody low-key night cinema shots with highlights
    if (med_y < 0.025 and p95 < 0.14) or std_y < 0.025:
        return {"total": -1.0, "sharpness": 0.0, "exposure": 0.0, "face": 0.0, "stillness": 0.0}

    sharp = float(np.sqrt(np.mean(laplace(luma) ** 2)))
    sharp_score = min(1.0, sharp / 0.08)
    eff_y = max(med_y, p95 * 0.55)
    blk_pen = max(0.0, blk - 0.55) * 1.5
    exp_score = max(0.0, 1.0 - abs(eff_y - 0.45) / 0.45) * max(0.0, 1.0 - 2.0 * hi_clip - blk_pen)
    contrast_score = min(1.0, std_y / 0.22)

    still_score = 1.0
    if prev_rgb is not None and prev_rgb.shape == frame_rgb.shape:
        diff = float(np.mean(np.abs(frame_rgb.astype(np.float32) - prev_rgb.astype(np.float32)))) / 255.0
        still_score = max(0.0, 1.0 - diff / 0.08)

    face_score = 0.0
    if face_det is not None:
        conf = float(face_det.get("confidence", 0.0))
        eyeline = float(face_det.get("eyeline_y_ratio", 0.5))
        eye_bonus = 1.0 if 0.22 <= eyeline <= 0.44 else 0.65
        size_bonus = min(1.0, float(face_det.get("face_height_ratio", 0.0)) / 0.22)
        face_score = conf * eye_bonus * (0.4 + 0.6 * size_bonus)

    total = 0.30 * sharp_score + 0.25 * exp_score + 0.12 * contrast_score + 0.13 * still_score + 0.20 * face_score
    return {
        "total": round(total, 5),
        "sharpness": round(sharp_score, 4),
        "exposure": round(exp_score, 4),
        "contrast": round(contrast_score, 4),
        "stillness": round(still_score, 4),
        "face": round(face_score, 4),
    }


def _parse_hex_rgb(val: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(val or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        except ValueError:
            return default
    return default


def generate_auto_cover(
    candidates: list[dict[str, Any]],
    out_dir: Path,
    *,
    width: int,
    height: int,
    project_name: str,
    v2_cfg: dict[str, Any],
    filename_stem: str = "cover",
) -> dict[str, Any]:
    """Automatically select the best cover frame and render crisp titled cover PNG + metadata.

    Each candidate dict contains: `clip_id`, `frame_index`, `frame_rgb`, optional `prev_rgb`,
    and optional `face_det`.
    """
    c_cfg = feature_dict(v2_cfg, "cover")
    if not c_cfg.get("enabled", True):
        return {"enabled": False, "applied": False, "skipped_reason": "disabled_by_config"}
    if not candidates:
        return {"enabled": True, "applied": False, "skipped_reason": "no_cover_candidates"}

    scored: list[tuple[float, dict[str, Any], dict[str, float]]] = []
    for cand in candidates:
        sc = _score_cover_candidate(cand["frame_rgb"], cand.get("prev_rgb"), cand.get("face_det"))
        scored.append((sc["total"], cand, sc))
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_cand, best_breakdown = scored[0]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_im = Image.fromarray(best_cand["frame_rgb"], mode="RGB")

    # Fit selected frame cleanly to target cover aspect (center-crop preserving aspect)
    src_ar = raw_im.width / float(max(1, raw_im.height))
    dst_ar = width / float(max(1, height))
    if abs(src_ar - dst_ar) > 0.02:
        if src_ar > dst_ar:
            crop_w = max(2, int(round(raw_im.height * dst_ar)))
            # Shift cover crop toward detected face if present
            face_det = best_cand.get("face_det")
            if face_det:
                fx = float(face_det["bbox"][0]) + 0.5 * float(face_det["bbox"][2])
                x0 = int(round(max(0, min(raw_im.width - crop_w, fx - crop_w * 0.5))))
            else:
                x0 = (raw_im.width - crop_w) // 2
            raw_im = raw_im.crop((x0, 0, x0 + crop_w, raw_im.height))
        else:
            crop_h = max(2, int(round(raw_im.width / dst_ar)))
            y0 = max(0, (raw_im.height - crop_h) // 3)
            raw_im = raw_im.crop((0, y0, raw_im.width, min(raw_im.height, y0 + crop_h)))

    clean_im = raw_im.resize((width, height), Image.Resampling.LANCZOS)
    cover_clean_path = out_dir / f"{filename_stem}_clean.png"
    clean_im.save(cover_clean_path)

    # Render titled cover with soft gradient scrim & safe typography avoiding subject face
    g_cfg = feature_dict(v2_cfg, "graphics")
    tpl_name = str(c_cfg.get("template") or g_cfg.get("template") or "editorial_clean")
    tpl = GRAPHICS_TEMPLATES.get(tpl_name, GRAPHICS_TEMPLATES["editorial_clean"])
    title = str(c_cfg.get("title") or project_name).strip()
    subtitle = str(c_cfg.get("subtitle") or "").strip()
    badge = str(c_cfg.get("badge") or "").strip()
    accent_rgb = _parse_hex_rgb(str(c_cfg.get("accent_color") or tpl["cover_accent_hex"]), (201, 164, 106))
    text_rgb = _parse_hex_rgb(str(c_cfg.get("text_color") or tpl["cover_text_hex"]), (247, 243, 234))

    rgba = clean_im.convert("RGBA")
    scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    s_arr = np.zeros((height, width, 4), dtype=np.uint8)
    # Smooth bottom gradient scrim covering lower 38% (never obscures upper-third face)
    y_start = int(height * 0.58)
    grad = np.linspace(0.0, 1.0, max(1, height - y_start), dtype=np.float32) ** 1.4
    s_arr[y_start:, :, 0] = 10
    s_arr[y_start:, :, 1] = 10
    s_arr[y_start:, :, 2] = 12
    s_arr[y_start:, :, 3] = np.rint(grad * 195.0).astype(np.uint8)[:, None]
    scrim = Image.fromarray(s_arr, mode="RGBA")
    rgba = Image.alpha_composite(rgba, scrim)

    draw = ImageDraw.Draw(rgba)
    min_side = min(width, height)
    f_title = load_font(max(24, round(min_side * 0.082)), style=tpl["cover_font_style"])
    f_sub = load_font(max(15, round(min_side * 0.035)), style="sans")
    f_badge = load_font(max(13, round(min_side * 0.026)), style="sans")

    margin_x = max(24, round(width * 0.065))
    max_text_w = width - margin_x * 2

    # Wrap cover title
    title_lines = post_edit._wrap_pil_lines(draw, title, f_title, max_text_w)[:2]
    sub_lines = post_edit._wrap_pil_lines(draw, subtitle, f_sub, max_text_w)[:2] if subtitle else []

    def _lh(fnt) -> int:
        bb = draw.textbbox((0, 0), "国Ag", font=fnt)
        return max(14, bb[3] - bb[1])

    lh_t = _lh(f_title)
    lh_s = _lh(f_sub)
    block_h = len(title_lines) * (lh_t + 8) + (len(sub_lines) * (lh_s + 6) + 14 if sub_lines else 0) + 16
    bottom_pad = round(height * (0.14 if height > width else 0.085))
    y = max(round(height * 0.52), height - bottom_pad - block_h)

    if badge:
        bb = draw.textbbox((0, 0), badge, font=f_badge)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        bx0, by0 = margin_x, max(20, round(height * 0.065))
        draw.rounded_rectangle([bx0, by0, bx0 + bw + 24, by0 + bh + 12], radius=6, fill=(14, 14, 18, 185), outline=(*accent_rgb, 230), width=2)
        draw.text((bx0 + 12 - bb[0], by0 + 6 - bb[1]), badge, font=f_badge, fill=(*accent_rgb, 255))

    # Accent bar above title
    draw.rectangle([margin_x, y, margin_x + max(42, round(min_side * 0.14)), y + max(3, round(min_side / 240))], fill=(*accent_rgb, 255))
    y += 14

    for ln in title_lines:
        bb = draw.textbbox((0, 0), ln, font=f_title)
        draw.text((margin_x + 2 - bb[0], y + 2 - bb[1]), ln, font=f_title, fill=(0, 0, 0, 160))
        draw.text((margin_x - bb[0], y - bb[1]), ln, font=f_title, fill=(*text_rgb, 255))
        y += lh_t + 8

    if sub_lines:
        y += 6
        for ln in sub_lines:
            bb = draw.textbbox((0, 0), ln, font=f_sub)
            draw.text((margin_x - bb[0], y - bb[1]), ln, font=f_sub, fill=(*accent_rgb, 245))
            y += lh_s + 6

    cover_path = out_dir / f"{filename_stem}.png"
    rgba.convert("RGB").save(cover_path)

    meta = {
        "enabled": True,
        "applied": True,
        "cover_path": str(cover_path.resolve()),
        "cover_clean_path": str(cover_clean_path.resolve()),
        "width": width,
        "height": height,
        "template": tpl_name,
        "title": title,
        "subtitle": subtitle,
        "selected_clip_id": best_cand["clip_id"],
        "selected_frame_index": int(best_cand["frame_index"]),
        "selected_score": best_score,
        "score_breakdown": best_breakdown,
        "candidates_evaluated": len(candidates),
    }
    write_json(out_dir / f"{filename_stem}_meta.json", meta)
    return meta
