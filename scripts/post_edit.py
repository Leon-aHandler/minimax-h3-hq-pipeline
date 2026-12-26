"""Cut local H3, Flow Omni and Veo footage into commercial-grade MP4s, stems, subtitles, and Edit IR.

Supports both:
  - Legacy / standard mode (100% backward-compatible 9:16 cut -> <name>.mp4, <name>-clean.mp4, <name>.srt)
  - Pro Commercial Post mode (`--profile pro` or top-level `"post"` config):
      * Canonical BT.709 TV color conform (fixes Flow's smpte170m / iec61966-2-1 hybrid bug)
      * Multi-aspect delivery: 9:16, 16:9, 2.39:1 (true scope or clean letterbox), 4:5, 1:1
      * Pro editorial primitives: dissolve / dip_to_black / fade_in / fade_out, crop_box reframe,
        video_override cutaways, scene_id, j_cut_s, l_cut_s, mute_native_audio
      * Linear-light scene auto-color matching (ASC CDL) via post_color.py
      * 12-bit optical film display prep (Pro-Mist / Halation / 3D LUT / edge optics / luma grain)
        via film_display_prep.py + optional Veo de-sheen & opt-in RTX-VSR upscale
      * Murch 4-stem audio post (A1 dialogue, A2 SFX, A3 roomtone, A4 ducked music, M&E, two-pass
        EBU R128 master) via post_audio.py
      * Safe-zone & cinema ASS subtitle presets (`douyin_safe_9x16`, `cinema_serif`, `commercial_sans`,
        `legacy`) + crisp deterministic PIL Title Card / Brand End-Card slates
      * Canonical `<out_dir>/<stem>.edit_ir.json` (`flow_edit_ir.v1`) for FCPXML/OTIO/EDL/JianYing & QC

Input JSON (times in seconds, end exclusive):
{"width": 720, "total_frames": 72, "clips": [
  {"src": "takes/08.mp4", "in": 0.25, "out": 3.8, "frames": 72, "gain": -1.5,
   "subs": [[0.3, 1.6, "这个蓝吧"], [1.7, 3.7, "感觉还是差点意思。"]]}
]}
Paths are absolute or relative to the JSON. Clips may reuse source files.
Per-clip subtitles use source times. Top-level subs use final cut times.
Gain is in dB. Use mute:true for deliberate silence. fit defaults to auto,
cropping at most 3% per dimension. Override with pad or crop per file or clip.
The default timeline length is 720 frames. Existing outputs are never replaced.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_loader import load_config, resolve_binary

try:
    import post_color as _color_engine
except ImportError:  # pragma: no cover - safe fallback if color engine absent
    _color_engine = None

try:
    import film_display_prep as _display_prep
except ImportError:  # pragma: no cover
    _display_prep = None

try:
    import post_audio as _audio_post
except ImportError:  # pragma: no cover
    _audio_post = None

CFG = load_config()
FF = resolve_binary(CFG["ffmpeg"], "ffmpeg")
PROBE = resolve_binary(CFG["ffprobe"], "ffprobe")
NAME = "EP03-Flow-30s"
FPS, RATE, DEFAULT_FRAMES = 24, 48000, 720
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

BT709_ENCODE_ARGS: list[str] = (
    list(_color_engine.BT709_ENCODE_ARGS)
    if _color_engine is not None and hasattr(_color_engine, "BT709_ENCODE_ARGS")
    else ["-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv"]
)

SUPPORTED_ASPECTS = ("9:16", "16:9", "2.39:1", "4:5", "1:1")
SUPPORTED_SUBTITLE_STYLES = ("legacy", "douyin_safe_9x16", "cinema_serif", "commercial_sans")
XFADE_TRANSITION_MAP = {
    "dissolve": "fade",
    "dip_to_black": "fadeblack",
    "fadewhite": "fadewhite",
    "wipeleft": "wipeleft",
    "wiperight": "wiperight",
    "smoothleft": "smoothleft",
    "smoothright": "smoothright",
}
SUPPORTED_TRANSITIONS = ("cut", "fade_in", *XFADE_TRANSITION_MAP.keys())

STYLE = """[Script Info]
ScriptType: v4.00+
PlayResX: 810
PlayResY: 1440
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Spoken,Microsoft YaHei,52,&H00F7FBFF,&H00FFFFFF,&H280E0B09,&H700F0905,-1,0,0,0,100,100,1,0,1,2.7,1.5,2,30,30,208,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"{label} must be a finite number")
    return value


def _even_round(value: float) -> int:
    return max(16, 2 * round(value / 2.0))


def _bt709_conform_filter(v: dict[str, Any] | None = None) -> str:
    """Normalize Flow's hybrid smpte170m / iec61966-2-1 / bt709 tags to canonical BT.709 TV."""
    if _color_engine is not None and hasattr(_color_engine, "build_bt709_conform_filter"):
        return _color_engine.build_bt709_conform_filter(v)
    stream = v or {}
    raw_cs = str(stream.get("color_space") or "").lower()
    raw_trc = str(stream.get("color_transfer") or "").lower()
    raw_rng = str(stream.get("color_range") or "").lower()
    in_m = "170m" if raw_cs in ("smpte170m", "170m") else "709"
    in_t = "iec61966-2-1" if raw_trc in ("iec61966-2-1", "srgb") else ("601" if in_m == "170m" else "709")
    in_r = "full" if raw_rng in ("pc", "jpeg", "full") else "limited"
    return (
        f"zscale=min={in_m}:tin={in_t}:pin=709:rin={in_r}:m=709:t=709:p=709:r=limited,"
        "format=yuv420p,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    )


def resolve_dimensions(
    edl: dict[str, Any],
    width: int | None = None,
    aspect_ratio: str | None = None,
) -> tuple[int, int, str, int]:
    """Resolve output (width, height, aspect_ratio, letterbox_bar_px).

    Preserves exact legacy 9:16 multiple-of-18 rule when aspect_ratio is '9:16'
    and no explicit height is set.
    """
    ar = str(aspect_ratio if aspect_ratio is not None else edl.get("aspect_ratio", "9:16"))
    require(ar in SUPPORTED_ASPECTS, f"Unsupported aspect_ratio {ar!r}; choose from {SUPPORTED_ASPECTS}")

    explicit_h = edl.get("height")
    post_cfg = edl.get("post") if isinstance(edl.get("post"), dict) else {}
    letterbox_bar_px = 0

    if ar == "9:16" and explicit_h is None:
        w = width if width is not None else edl.get("width", 720)
        require(type(w) is int and w > 0 and w % 18 == 0, "Use a multiple of 18, e.g. 720, 810, 1080")
        h = w * 16 // 9
    else:
        default_w = {"9:16": 720, "16:9": 1920, "2.39:1": 1920, "4:5": 1080, "1:1": 1080}[ar]
        w = width if width is not None else edl.get("width", default_w)
        require(type(w) is int and w >= 16 and w % 2 == 0, f"Width for {ar} must be an even integer >= 16")
        if explicit_h is not None:
            require(type(explicit_h) is int and explicit_h >= 16 and explicit_h % 2 == 0,
                    "height must be an even integer >= 16")
            h = explicit_h
        elif ar == "9:16":
            h = _even_round(w * 16 / 9)
        elif ar == "16:9":
            h = _even_round(w * 9 / 16)
        elif ar == "2.39:1":
            scope_mode = str(edl.get("scope_mode", post_cfg.get("scope_mode", "true_scope")))
            require(scope_mode in ("true_scope", "letterbox"),
                    f"Invalid scope_mode {scope_mode!r}; expected 'true_scope' or 'letterbox'")
            if scope_mode == "letterbox":
                h = _even_round(w * 9 / 16)
                active_h = _even_round(w / 2.39)
                letterbox_bar_px = max(0, (h - active_h) // 2)
            else:
                h = _even_round(w / 2.39)
        elif ar == "4:5":
            h = _even_round(w * 5 / 4)
        else:  # 1:1
            h = w

    if "letterbox_bar_px" in post_cfg and post_cfg["letterbox_bar_px"] is not None:
        lb = post_cfg["letterbox_bar_px"]
        require(type(lb) is int and 0 <= lb * 2 < h, "Invalid letterbox_bar_px")
        letterbox_bar_px = lb

    return w, h, ar, letterbox_bar_px


def target_frames(edl, frames=None, duration=None):
    if duration is not None:
        count = number(duration, "duration") * FPS
        require(abs(count - round(count)) < 1e-8, "Duration must be an exact multiple of 1/24 s")
        frames = round(count)
    if frames is None:
        frames = edl.get("total_frames", DEFAULT_FRAMES)
    require(type(frames) is int and frames > 0, "Target frame count must be a positive integer")
    return frames


def _validate_stem_name(name: str) -> None:
    require(
        re.fullmatch(r"[\w-][\w .-]*", name)
        and name[-1] not in ". "
        and not re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]", name.split(".")[0].strip(), re.I),
        "Use a plain filename stem for --name",
    )


def destinations(directory, name):
    _validate_stem_name(name)
    directory = directory.resolve()
    require(not directory.exists() or directory.is_dir(), f"Not a directory: {directory}")
    paths = [directory / (name + suffix) for suffix in (".mp4", "-clean.mp4", ".srt")]
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f"Refusing to overwrite {path}. Choose another --name or --out-dir.")
    return paths


def check_extra_destinations(paths: list[Path]) -> None:
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f"Refusing to overwrite {path}. Choose another --name or --out-dir.")


def publish(files, outputs):
    # Same-volume link creates the destination atomically, failing on late collisions.
    created = []
    try:
        for src, dst in zip(files, outputs, strict=True):
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            created.append((src, dst))
    except BaseException:
        for src, dst in created:
            if dst.exists() and dst.samefile(src):
                dst.unlink()
        raise


def stamp(frame, ass=False):
    # ASS uses hundredths. Round down so a cue shows on its first frame.
    scale = 100 if ass else 1000
    sec, rem = divmod(frame * scale // FPS if ass else round(frame * scale / FPS), scale)
    minute, second = divmod(sec, 60)
    hour, minute = divmod(minute, 60)
    if ass:
        return f"{hour}:{minute:02d}:{second:02d}.{rem:02d}"
    return f"{hour:02d}:{minute:02d}:{second:02d},{rem:03d}"


def build_ass_header(
    style: str = "legacy",
    aspect_ratio: str = "9:16",
    letterbox_bar_px: int = 0,
    out_height: int | None = None,
    font_override: str | None = None,
) -> str:
    """Build ASS [Script Info] + [V4+ Styles] header for cinema & safe-zone presets.

    Uses static bold CJK fonts on Windows (Microsoft YaHei / STZhongsong) because
    DirectWrite libass renders NotoSansSC-VF.ttf at hairline weight 100 regardless
    of ASS Bold=-1. Callers can still override via ``font_override``.
    """
    require(style in SUPPORTED_SUBTITLE_STYLES,
            f"Unsupported subtitle_style {style!r}; expected one of {SUPPORTED_SUBTITLE_STYLES}")
    if style == "legacy" and aspect_ratio == "9:16" and not font_override:
        return STYLE

    play_dims = {
        "9:16": (810, 1440),
        "16:9": (1920, 1080),
        "2.39:1": (1920, 1080 if letterbox_bar_px > 0 else 804),
        "4:5": (1080, 1350),
        "1:1": (1080, 1080),
    }
    px, py = play_dims.get(aspect_ratio, (810, 1440))

    # Scale letterbox bar into PlayResY coordinates if letterboxed
    scaled_lb = 0
    if letterbox_bar_px > 0 and out_height and out_height > 0:
        scaled_lb = round(letterbox_bar_px * py / out_height)

    has_stzhongsong = Path(r"C:\Windows\Fonts\STZHONGS.TTF").is_file()

    if style == "legacy":
        font = font_override or "Microsoft YaHei"
        fontsize = max(24, round(52 * py / 1440))
        primary, outline_c, back_c = "&H00F7FBFF", "&H280E0B09", "&H700F0905"
        bold, spacing, outline, shadow = -1, 1.0, 2.7, 1.5
        margin_lr = max(30, round(px * 0.04))
        margin_v = round(py * 208 / 1440)
    elif style == "douyin_safe_9x16":
        # Static bold msyhbd.ttc gives punchy mobile stroke weight; >= 320 on PlayResY=1440 (23.6% clearance)
        font = font_override or "Microsoft YaHei"
        fontsize = max(28, round(48 * py / 1440))
        primary, outline_c, back_c = "&H00FAF8F5", "&H20100E0C", "&H640A0806"
        bold, spacing, outline, shadow = -1, 1.2, 2.6, 1.3
        margin_lr = max(44, round(px * 0.06))
        margin_v = max(340, round(py * 0.236)) if py == 1440 else round(py * 0.236)
    elif style == "cinema_serif":
        font = font_override or ("STZhongsong" if has_stzhongsong else "Noto Serif SC")
        fontsize = 44 if aspect_ratio == "9:16" else max(38, round(48 * py / 1080))
        primary, outline_c, back_c = "&H00F2EFE9", "&H2C0A0908", "&H68080706"
        bold, spacing, outline, shadow = 0, 1.8, 2.0, 1.1
        margin_lr = max(48, round(px * 0.07))
        if aspect_ratio == "9:16":
            margin_v = max(332, round(py * 0.231))
        elif scaled_lb > 0:
            margin_v = max(scaled_lb + 22, round(py * 0.075))
        else:
            margin_v = max(56, round(py * 0.072))
    else:  # commercial_sans
        font = font_override or "Microsoft YaHei"
        fontsize = 46 if aspect_ratio == "9:16" else max(38, round(48 * py / 1080))
        primary, outline_c, back_c = "&H00FFFFFF", "&H240C0C0C", "&H60080808"
        bold, spacing, outline, shadow = -1, 1.0, 2.4, 1.1
        margin_lr = max(48, round(px * 0.065))
        if aspect_ratio == "9:16":
            margin_v = max(332, round(py * 0.231))
        elif scaled_lb > 0:
            margin_v = max(scaled_lb + 24, round(py * 0.08))
        else:
            margin_v = max(60, round(py * 0.078))

    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {px}\n"
        f"PlayResY: {py}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: TV.709\n\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
        "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
        "Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Spoken,{font},{fontsize},{primary},&H00FFFFFF,{outline_c},{back_c},"
        f"{bold},0,0,0,100,100,{spacing},0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def captions(
    cues,
    total,
    *,
    style: str = "legacy",
    aspect_ratio: str = "9:16",
    letterbox_bar_px: int = 0,
    out_height: int | None = None,
    font_override: str | None = None,
):
    header = build_ass_header(
        style=style,
        aspect_ratio=aspect_ratio,
        letterbox_bar_px=letterbox_bar_px,
        out_height=out_height,
        font_override=font_override,
    )
    srt, ass, prev = "", header, 0
    normalized = []
    for raw in cues:
        if len(raw) == 4:
            a, b, line, speaker = raw
        else:
            a, b, line = raw
            speaker = ""
        normalized.append((a, b, line, speaker))
    for i, (a, b, line, speaker) in enumerate(sorted(normalized, key=lambda x: (x[0], x[1])), 1):
        require(prev <= a < b <= total and line.strip(), f"Invalid or overlapping cue {i}: {line}")
        prev = b
        line = line.replace("\r", "").strip()
        srt += f"{i}\n{stamp(a)} --> {stamp(b)}\n{line}\n\n"
        safe_line = line.replace("{", "｛").replace("}", "｝").replace("\n", "\\N")
        safe_spk = str(speaker or "").replace(",", " ").replace("\n", " ").strip()
        ass += f"Dialogue: 0,{stamp(a, True)},{stamp(b, True)},Spoken,{safe_spk},0,0,0,,{safe_line}\n"
    return srt, ass


def add_cues(target, cues, start, end, offset, frames, default_speaker: str = ""):
    require(isinstance(cues, list), "subs must be an array of [start, end, line]")
    for item in cues:
        require(isinstance(item, list) and len(item) in (3, 4), f"Invalid cue: {item!r}")
        if len(item) == 4:
            a, b, line, speaker = item
            require(isinstance(speaker, str), f"Speaker must be a string: {item!r}")
        else:
            a, b, line = item
            speaker = default_speaker
        require(
            start <= number(a, "start") < number(b, "end") <= end
            and isinstance(line, str)
            and "\0" not in line,
            f"Cue outside [{start}, {end}): {item!r}",
        )
        first = offset + round((a - start) * frames / (end - start))
        after = offset + round((b - start) * frames / (end - start))
        target.append((first, after, line, speaker))


def inspect(path, decode=False):
    args = [
        PROBE, "-protocol_whitelist", "file", "-v", "error", "-of", "json", "-show_entries",
        "stream=codec_type,width,height,duration,sample_aspect_ratio,avg_frame_rate,"
        "sample_rate,channels,nb_read_frames,pix_fmt,color_range,color_space,"
        "color_transfer,color_primaries:stream_side_data=rotation:format=duration",
    ]
    data = json.loads(subprocess.check_output(args + (["-count_frames"] if decode else []) + [path]))
    streams = data["streams"]
    v = next((s for s in streams if s["codec_type"] == "video"), None)
    require(v, f"No video in {path}")
    a = next((s for s in streams if s["codec_type"] == "audio"), None)
    return v, a, float(data["format"].get("duration", v.get("duration", 0)))


def _crop_box_filter(v: dict[str, Any], crop_box: Any) -> tuple[str, dict[str, Any]]:
    """Build optional pre-scale crop filter from normalized [0..1] or pixel [x, y, w, h] box."""
    if crop_box is None:
        return "", v
    if isinstance(crop_box, dict):
        vals = [crop_box["x"], crop_box["y"], crop_box["w"], crop_box["h"]]
    else:
        require(isinstance(crop_box, (list, tuple)) and len(crop_box) == 4,
                "crop_box must be [x, y, w, h] or {x, y, w, h}")
        vals = list(crop_box)
    vals = [float(number(val, "crop_box")) for val in vals]
    vw, vh = int(v["width"]), int(v["height"])
    rotated = any(int(s.get("rotation", 0)) % 180 for s in v.get("side_data_list", []))
    dw, dh = (vh, vw) if rotated else (vw, vh)

    if all(0.0 <= val <= 1.0 for val in vals) and vals[2] > 0 and vals[3] > 0:
        x = 2 * round((vals[0] * dw) / 2.0)
        y = 2 * round((vals[1] * dh) / 2.0)
        cw = max(2, 2 * round((vals[2] * dw) / 2.0))
        ch = max(2, 2 * round((vals[3] * dh) / 2.0))
    else:
        x = 2 * round(vals[0] / 2.0)
        y = 2 * round(vals[1] / 2.0)
        cw = max(2, 2 * round(vals[2] / 2.0))
        ch = max(2, 2 * round(vals[3] / 2.0))

    x = max(0, min(dw - 2, x))
    y = max(0, min(dh - 2, y))
    cw = max(2, min(dw - x, cw))
    ch = max(2, min(dh - y, ch))
    # Keep even dimensions
    cw -= cw % 2
    ch -= ch % 2
    require(cw >= 2 and ch >= 2, f"Invalid crop_box {crop_box!r} for {dw}x{dh}")

    v_after = dict(v)
    v_after["width"] = cw
    v_after["height"] = ch
    v_after["side_data_list"] = []
    return f"crop={cw}:{ch}:{x}:{y}", v_after


def fit_filter(v, w, h, mode):
    sar = v.get("sample_aspect_ratio", "")
    ratio = v["width"] / v["height"]
    if sar and sar not in ("N/A", "0:1"):
        ratio *= float(Fraction(sar.replace(":", "/")))
    if any(int(s.get("rotation", 0)) % 180 for s in v.get("side_data_list", [])):
        ratio = 1 / ratio
    require(mode in ("auto", "pad", "crop"), f"Invalid fit {mode}")
    crop = mode == "crop" or (mode == "auto" and min(ratio * h / w, w / (h * ratio)) >= .97)
    # Use even intermediate sizes for chroma alignment, accounting for sample aspect and rotation.
    scale = (max if crop else min)(w / ratio, h)
    align = math.ceil if crop else math.floor
    sw = max(2, 2 * align(round(scale * ratio / 2, 8)))
    sh = max(2, 2 * align(round(scale / 2, 8)))
    finish = f"crop={w}:{h}" if crop else f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    return f"scale={sw}:{sh}:flags=lanczos,setsar=1,{finish}"


def tempo(speed):
    # atempo above 2 can skip samples. Chain moderate factors for larger changes.
    if abs(speed - 1) < 1e-8:
        return []
    count = max(1, math.ceil(abs(math.log2(speed))))
    return [f"atempo={speed ** (1/count):.10f}"] * count


def _parse_transition_in(raw: Any, clip_idx: int) -> dict[str, Any]:
    if raw is None or raw == "cut":
        return {"type": "cut", "frames": 0}
    if isinstance(raw, str):
        t_type = raw
        t_frames = 12
    elif isinstance(raw, dict):
        t_type = str(raw.get("type", "cut"))
        if raw.get("frames") is not None:
            t_frames = int(raw["frames"])
        elif raw.get("duration_s") is not None:
            t_frames = round(number(raw["duration_s"], "transition_in.duration_s") * FPS)
        else:
            t_frames = 0 if t_type == "cut" else 12
    else:
        raise ValueError(f"Invalid transition_in on clip {clip_idx + 1}: {raw!r}")
    require(t_type in SUPPORTED_TRANSITIONS,
            f"Unsupported transition_in {t_type!r}; choose from {SUPPORTED_TRANSITIONS}")
    if t_type == "cut":
        return {"type": "cut", "frames": 0}
    require(type(t_frames) is int and t_frames > 0, f"Transition frames must be positive on clip {clip_idx + 1}")
    if t_type in XFADE_TRANSITION_MAP:
        require(clip_idx > 0, f"{t_type} transition_in is only valid on clip index >= 2")
    return {"type": t_type, "frames": t_frames}


def _parse_fade_frames(clip: dict[str, Any], key_frames: str, key_s: str, transition_key: str, match_type: str) -> int:
    if clip.get(key_frames) is not None:
        val = clip[key_frames]
        require(type(val) is int and val >= 0, f"{key_frames} must be a non-negative integer")
        return val
    if clip.get(key_s) is not None:
        val = number(clip[key_s], key_s)
        require(val >= 0, f"{key_s} must be >= 0")
        return round(val * FPS)
    tr = clip.get(transition_key)
    if tr == match_type:
        return 12
    if isinstance(tr, dict) and tr.get("type") == match_type:
        if tr.get("frames") is not None:
            return int(tr["frames"])
        if tr.get("duration_s") is not None:
            return round(number(tr["duration_s"], f"{transition_key}.duration_s") * FPS)
        return 12
    return 0


def _merge_pro_post_config(
    edl: dict[str, Any],
    *,
    profile: str,
    aspect_ratio: str,
    optical_preset: str | None = None,
    audio_profile: str | None = None,
    subtitle_style: str | None = None,
) -> dict[str, Any]:
    """Build effective post config dictionary respecting --profile pro defaults and EDL overrides."""
    raw_post = edl.get("post")
    if raw_post is not None:
        require(isinstance(raw_post, dict), "post must be a JSON object")
    user_post = dict(raw_post or {})

    if profile == "pro":
        default_sub = "douyin_safe_9x16" if aspect_ratio == "9:16" else "commercial_sans"
        merged: dict[str, Any] = {
            "color_match": "auto",
            "optical_preset": "commercial_warm_lifestyle",
            "clean_veo": True,
            "upscale_vsr": False,
            "audio_profile": "commercial_web",
            "room_tone": "auto",
            "bgm": None,
            "sfx": [],
            "audio_vacuum": [],
            "subtitle_style": default_sub,
            "title_card": None,
            "end_card": None,
            "crossfade_ms": 28.0,
        }
        merged.update(user_post)
    else:
        merged = {
            "color_match": False,
            "optical_preset": None,
            "clean_veo": False,
            "upscale_vsr": False,
            "audio_profile": None,
            "room_tone": False,
            "bgm": None,
            "sfx": [],
            "audio_vacuum": [],
            "subtitle_style": "legacy",
            "title_card": None,
            "end_card": None,
        }
        merged.update(user_post)

    if optical_preset is not None:
        merged["optical_preset"] = None if optical_preset == "none" else optical_preset
    if audio_profile is not None:
        merged["audio_profile"] = audio_profile
    if subtitle_style is not None:
        merged["subtitle_style"] = subtitle_style

    # Validate selected presets early
    opt = merged.get("optical_preset")
    if opt and opt != "none":
        require(_display_prep is not None and opt in _display_prep.PRESETS,
                f"Unknown optical_preset {opt!r}")
    ap = merged.get("audio_profile")
    if ap:
        require(_audio_post is not None and ap in _audio_post.AUDIO_PROFILES,
                f"Unknown audio_profile {ap!r}")
    sub_s = merged.get("subtitle_style", "legacy")
    require(sub_s in SUPPORTED_SUBTITLE_STYLES, f"Unknown subtitle_style {sub_s!r}")

    return merged


def _resolve_slate_frames(spec: Any, label: str) -> int:
    if not spec:
        return 0
    require(isinstance(spec, dict), f"{label} must be a JSON object")
    if spec.get("frames") is not None:
        f = spec["frames"]
        require(type(f) is int and f > 0, f"{label}.frames must be a positive integer")
        return f
    dur = number(spec.get("duration_s", 2.0), f"{label}.duration_s")
    require(dur > 0, f"{label}.duration_s must be positive")
    return max(1, round(dur * FPS))


def _load_pil_font(style: str, size: int, weight: int = 600):
    from PIL import ImageFont

    if style == "serif":
        candidates = [
            Path(r"C:\Windows\Fonts\NotoSerifSC-VF.ttf"),
            Path(r"C:\Windows\Fonts\STSONG.TTF"),
            Path(r"C:\Windows\Fonts\msyh.ttc"),
        ]
    else:
        candidates = [
            Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
            Path(r"C:\Windows\Fonts\msyhbd.ttc"),
            Path(r"C:\Windows\Fonts\msyh.ttc"),
        ]
    for path in candidates:
        if path.is_file():
            font = ImageFont.truetype(str(path), size)
            try:
                font.set_variation_by_axes([weight])
            except Exception:
                pass
            return font
    return ImageFont.load_default()


def _parse_hex_color(value: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(value, str):
        return default
    s = value.strip().lstrip("#")
    if len(s) == 6:
        try:
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        except ValueError:
            return default
    return default


def _wrap_pil_lines(draw, text: str, font, max_w: int) -> list[str]:
    lines: list[str] = []
    for raw_line in str(text).splitlines():
        cur = ""
        for ch in raw_line:
            cand = cur + ch
            bbox = draw.textbbox((0, 0), cand, font=font)
            if cur and (bbox[2] - bbox[0]) > max_w:
                lines.append(cur)
                cur = ch
            else:
                cur = cand
        if cur:
            lines.append(cur)
    return lines


def _render_slate_png(spec: dict[str, Any], w: int, h: int, out_png: Path, base_dir: Path) -> Path:
    """Deterministically render a crisp commercial Title Card / Brand End-Card PNG via PIL."""
    from PIL import Image, ImageDraw

    bg = _parse_hex_color(spec.get("bg_color", "#0D0C0B"), (13, 12, 11))
    fg = _parse_hex_color(spec.get("text_color", "#F5F0E6"), (245, 240, 230))
    accent = _parse_hex_color(spec.get("accent_color", "#C9A46A"), (201, 164, 106))
    font_style = str(spec.get("font_style", "serif"))

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    min_side = min(w, h)
    # Subtle fine architectural border
    inset = max(14, round(min_side * 0.045))
    border_col = tuple(int(bg[i] * 0.65 + accent[i] * 0.35) for i in range(3))
    draw.rectangle([inset, inset, w - inset, h - inset], outline=border_col, width=max(1, round(min_side / 540)))

    title_text = str(spec.get("title", "")).strip()
    subtitle_text = str(spec.get("subtitle", "")).strip()
    cta_text = str(spec.get("cta", "")).strip()

    title_font = _load_pil_font(font_style, max(24, round(min_side * 0.072)), weight=650)
    sub_font = _load_pil_font("sans" if font_style == "sans" else "serif", max(16, round(min_side * 0.036)), weight=420)
    cta_font = _load_pil_font("sans", max(15, round(min_side * 0.030)), weight=500)

    max_w = int(w * 0.80)
    title_lines = _wrap_pil_lines(draw, title_text, title_font, max_w) if title_text else []
    sub_lines = _wrap_pil_lines(draw, subtitle_text, sub_font, max_w) if subtitle_text else []
    cta_lines = _wrap_pil_lines(draw, cta_text, cta_font, max_w) if cta_text else []

    # Optional crisp logo PNG
    logo_img = None
    if spec.get("logo_path"):
        lp = Path(spec["logo_path"])
        if not lp.is_absolute():
            lp = (base_dir / lp).resolve(strict=True)
        with Image.open(lp) as raw_logo:
            logo = raw_logo.convert("RGBA")
            max_logo = max(48, round(min_side * 0.22))
            logo.thumbnail((max_logo, max_logo), Image.Resampling.LANCZOS)
            logo_img = logo

    def _line_h(font, text="国Ag") -> int:
        bb = draw.textbbox((0, 0), text, font=font)
        return max(12, bb[3] - bb[1])

    lh_title = _line_h(title_font)
    lh_sub = _line_h(sub_font)
    lh_cta = _line_h(cta_font)
    gap = max(12, round(min_side * 0.025))

    total_block_h = 0
    if logo_img is not None:
        total_block_h += logo_img.height + gap * 2
    if title_lines:
        total_block_h += len(title_lines) * (lh_title + 8) + gap
    if title_lines and (sub_lines or cta_lines):
        total_block_h += gap + 4
    if sub_lines:
        total_block_h += len(sub_lines) * (lh_sub + 6) + gap
    if cta_lines:
        total_block_h += len(cta_lines) * (lh_cta + 6) + gap

    y = max(inset + 20, (h - total_block_h) // 2)

    if logo_img is not None:
        lx = (w - logo_img.width) // 2
        img.paste(logo_img, (lx, y), logo_img)
        y += logo_img.height + gap * 2

    for line in title_lines:
        bb = draw.textbbox((0, 0), line, font=title_font)
        tx = (w - (bb[2] - bb[0])) // 2 - bb[0]
        draw.text((tx, y), line, font=title_font, fill=fg)
        y += lh_title + 8

    if title_lines and (sub_lines or cta_lines):
        rule_w = max(40, round(min_side * 0.16))
        y += gap // 2
        draw.rectangle([(w - rule_w) // 2, y, (w + rule_w) // 2, y + max(2, round(min_side / 360))], fill=accent)
        y += gap

    sub_fill = tuple(int(fg[i] * 0.78 + bg[i] * 0.22) for i in range(3))
    for line in sub_lines:
        bb = draw.textbbox((0, 0), line, font=sub_font)
        tx = (w - (bb[2] - bb[0])) // 2 - bb[0]
        draw.text((tx, y), line, font=sub_font, fill=sub_fill)
        y += lh_sub + 6

    if cta_lines:
        y += gap
        for line in cta_lines:
            bb = draw.textbbox((0, 0), line, font=cta_font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            pad_x, pad_y = max(16, round(min_side * 0.03)), max(8, round(min_side * 0.014))
            rx0, ry0 = (w - tw) // 2 - pad_x, y - pad_y
            rx1, ry1 = (w + tw) // 2 + pad_x, y + th + pad_y
            draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=max(6, pad_y), outline=accent, width=max(1, round(min_side / 420)))
            draw.text(((w - tw) // 2 - bb[0], y - bb[1]), line, font=cta_font, fill=accent)
            y += th + pad_y * 2 + 8

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def _render_slate_mp4(png_path: Path, out_mp4: Path, frames: int, fade_frames: int = 10) -> Path:
    """Convert deterministic slate PNG to exact CFR 24fps BT.709 TV MP4."""
    fade = min(max(0, int(fade_frames)), frames // 3)
    vf_parts = [
        f"fps={FPS}",
        f"trim=end_frame={frames}",
        f"settb=1/{FPS}",
        "setpts=N",
        "scale=in_color_matrix=auto:out_color_matrix=bt709:out_range=tv",
        "format=yuv420p",
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
    ]
    if fade > 0:
        vf_parts.append(f"fade=t=in:s=0:n={fade}")
        vf_parts.append(f"fade=t=out:s={max(0, frames - fade)}:n={fade}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(FF), "-hide_banner", "-nostdin", "-y", "-v", "error", "-xerror",
            "-loop", "1", "-framerate", str(FPS), "-i", str(png_path),
            "-vf", ",".join(vf_parts),
            "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p",
            *BT709_ENCODE_ARGS,
            "-r", str(FPS), "-fps_mode", "cfr", "-an", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
        creationflags=FLAGS,
    )
    return out_mp4


def build_edit_plan(
    edl: dict[str, Any],
    base: Path,
    total: int,
    width: int | None = None,
    *,
    aspect_ratio: str | None = None,
    profile: str = "legacy",
    post_cfg: dict[str, Any] | None = None,
    color_report: dict[str, Any] | None = None,
    stage_dir: Path | None = None,
    use_external_audio: bool = False,
    vsr_map: dict[Path, Path] | None = None,
    title_slate_path: Path | None = None,
    end_slate_path: Path | None = None,
    title_frames: int = 0,
    end_frames: int = 0,
    audio_input_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compile full editorial video/audio filtergraph, subtitles, clip records, and markers."""
    w, h, ar, letterbox_bar_px = resolve_dimensions(edl, width=width, aspect_ratio=aspect_ratio)
    clips = edl.get("clips")
    require(isinstance(clips, list) and clips and all(isinstance(c, dict) for c in clips),
            "clips must be a nonempty array of objects")
    require(all(type(c.get("frames")) is int and c["frames"] > 0 for c in clips), "frames must be positive integers")

    # Parse transitions and validate net editorial frame count BEFORE probing any media
    transitions: list[dict[str, Any]] = []
    xfade_overlaps = 0
    for i, c in enumerate(clips):
        tr = _parse_transition_in(c.get("transition_in"), i)
        if tr["type"] in XFADE_TRANSITION_MAP:
            prev_f = clips[i - 1]["frames"]
            require(0 < tr["frames"] < min(prev_f, c["frames"]),
                    f"Clip {i + 1} transition overlap {tr['frames']} must be < min({prev_f}, {c['frames']})")
            xfade_overlaps += tr["frames"]
        transitions.append(tr)

    net_clip_frames = sum(c["frames"] for c in clips) - xfade_overlaps
    require(net_clip_frames == total,
            f"Timeline is {net_clip_frames} frames, expected {total}, delta {total - net_clip_frames:+d}")

    final_total = total + title_frames + end_frames
    eff_post = post_cfg or {}
    sub_style = str(eff_post.get("subtitle_style", "legacy"))

    cues: list[tuple[int, int, str, str]] = []
    add_cues(cues, edl.get("subs", []), 0, total / FPS, title_frames, total)

    metadata: dict[Path, tuple[dict[str, Any], dict[str, Any] | None, float]] = {}
    inputs: list[str] = []
    input_idx = 0
    graph: list[str] = []
    clip_records: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    video_nodes: list[tuple[str, int, dict[str, Any]]] = []  # (pad_name, frames, transition_in)

    cdl_by_idx: dict[int, dict[str, Any]] = {}
    if color_report and isinstance(color_report.get("clips"), list):
        for entry in color_report["clips"]:
            cdl_by_idx[int(entry["index"])] = entry

    if title_frames > 0 and title_slate_path is not None:
        inputs += ["-protocol_whitelist", "file", "-threads", "2", "-i", str(title_slate_path)]
        graph.append(
            f"[{input_idx}:v:0]trim=end_frame={title_frames},settb=1/{FPS},setpts=N,format=yuv420p[v_title]"
        )
        video_nodes.append(("v_title", title_frames, {"type": "cut", "frames": 0}))
        markers.append({"frame": 0, "name": "Title Card", "note": str((eff_post.get("title_card") or {}).get("title", ""))})
        input_idx += 1

    offset = title_frames
    prev_scene_id: str | None = None
    audio_pad_names: list[str] = []

    for i, c in enumerate(clips):
        require(isinstance(c.get("src"), str) and c["src"].strip(), f"Missing src in clip {i + 1}")
        src = (base / c["src"]).resolve(strict=True)
        require(src.is_file(), f"Expected a local media file: {src}")
        if src not in metadata:
            metadata[src] = inspect(src)
        v_src, a_src, dur_src = metadata[src]
        duration = float(v_src.get("duration", dur_src))

        x = number(c.get("in", 0), "in")
        y = number(c.get("out", duration), "out")
        n = c["frames"]
        gain = number(c.get("gain", 0), "gain")
        require(0 <= x < min(y, duration) and y <= duration + .0011,
                f"Clip {i + 1} invalid range [{x}, {y}) for {src.name} ({duration}s)")

        mute_val = c.get("mute", False)
        require(type(mute_val) is bool, "mute must be true or false")
        mute_native = c.get("mute_native_audio", False)
        require(type(mute_native) is bool, "mute_native_audio must be true or false")
        is_muted = mute_val or mute_native
        require(a_src or is_muted, f"{src.name} has no audio. Use mute:true for deliberate silence.")

        j_cut_s = number(c.get("j_cut_s", 0.0), "j_cut_s")
        l_cut_s = number(c.get("l_cut_s", 0.0), "l_cut_s")
        require(j_cut_s >= 0 and l_cut_s >= 0, "j_cut_s and l_cut_s must be >= 0")

        # Handle optional cutaway video_override (picture from override, audio preserved from src)
        v_ov = c.get("video_override")
        if v_ov:
            if isinstance(v_ov, str):
                ov_spec = {"src": v_ov}
            else:
                require(isinstance(v_ov, dict) and isinstance(v_ov.get("src"), str) and v_ov["src"].strip(),
                        f"Clip {i + 1} invalid video_override")
                ov_spec = v_ov
            v_path = (base / ov_spec["src"]).resolve(strict=True)
            require(v_path.is_file(), f"Expected a local video_override file: {v_path}")
            if v_path not in metadata:
                metadata[v_path] = inspect(v_path)
            v_meta, _, ov_dur = metadata[v_path]
            ov_duration = float(v_meta.get("duration", ov_dur))
            vx = number(ov_spec.get("in", 0), "video_override.in")
            vy = number(ov_spec.get("out", ov_duration), "video_override.out")
            require(0 <= vx < min(vy, ov_duration) and vy <= ov_duration + .0011,
                    f"Clip {i + 1} invalid video_override range [{vx}, {vy})")
            v_fit_mode = ov_spec.get("fit", c.get("fit", edl.get("fit", "auto")))
            v_crop_box = ov_spec.get("crop_box", c.get("crop_box"))
        else:
            v_path = src
            v_meta = v_src
            vx, vy = x, y
            v_fit_mode = c.get("fit", edl.get("fit", "auto"))
            v_crop_box = c.get("crop_box")

        # Optional RTX-VSR upscaled path replacement for picture input
        actual_v_path = (vsr_map or {}).get(v_path, v_path)
        if actual_v_path != v_path:
            if actual_v_path not in metadata:
                metadata[actual_v_path] = inspect(actual_v_path)
            v_meta = metadata[actual_v_path][0]

        tr_in = transitions[i]
        overlap_f = tr_in["frames"] if tr_in["type"] in XFADE_TRANSITION_MAP else 0
        clip_tl_in = offset - overlap_f

        speed = (y - x) * FPS / n
        v_speed = (vy - vx) * FPS / n
        samples = n * (RATE // FPS)

        # Video input
        v_seek = max(0.0, vx - 0.5)
        v_start, v_end = vx - v_seek, vy - v_seek
        v_in_idx = input_idx
        inputs += ["-protocol_whitelist", "file", "-threads", "2", "-ss", f"{v_seek:.9f}", "-i", str(actual_v_path)]
        input_idx += 1

        # Build per-clip video filter chain:
        # trim/retime/CFR 24fps -> BT.709 conform -> optional crop_box -> fit_filter -> optional CDL -> optional fade_in/out
        crop_str, v_after_crop = _crop_box_filter(v_meta, v_crop_box)
        fit = fit_filter(v_after_crop, w, h, v_fit_mode)
        bt709_vf = _bt709_conform_filter(v_meta)

        v_chain = [
            f"[{v_in_idx}:v:0]trim=end={v_end:.9f}",
            "settb=AVTB",
            f"setpts=(PTS-{v_start:.9f}/TB)/{v_speed:.12f}",
            f"fps={FPS}:start_time=0:round=near:eof_action=pass",
            f"tpad=stop_mode=clone:stop={n}",
            f"trim=end_frame={n}",
            f"settb=1/{FPS}",
            "setpts=N",
            bt709_vf,
        ]
        if crop_str:
            v_chain.append(crop_str)
        v_chain.append(fit)

        # Apply per-clip ASC CDL from post_color if computed
        cdl_entry = cdl_by_idx.get(i)
        cdl_dict = {"slope": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "saturation": 1.0}
        if cdl_entry:
            cdl_dict = cdl_entry["cdl"]
            if cdl_entry.get("ffmpeg_filter"):
                v_chain.append(cdl_entry["ffmpeg_filter"])

        v_chain.append("format=yuv420p")

        fade_in_f = _parse_fade_frames(c, "fade_in_frames", "fade_in_s", "transition_in", "fade_in")
        fade_out_f = _parse_fade_frames(c, "fade_out_frames", "fade_out_s", "transition_out", "fade_out")
        if fade_in_f > 0:
            v_chain.append(f"fade=t=in:s=0:n={min(fade_in_f, n)}")
        if fade_out_f > 0:
            fn = min(fade_out_f, n)
            v_chain.append(f"fade=t=out:s={max(0, n - fn)}:n={fn}")

        v_chain.append(f"settb=1/{FPS},setpts=N[v{i}]")
        graph.append(",".join(v_chain))
        video_nodes.append((f"v{i}", n, tr_in))

        # Keep the inline audio chain only for projects without a post_audio master.
        if not use_external_audio:
            if v_ov and actual_v_path != src and not is_muted:
                a_seek = max(0.0, x - 0.5)
                a_start, a_end = x - a_seek, y - a_seek
                a_in_idx = input_idx
                inputs += ["-protocol_whitelist", "file", "-threads", "2", "-ss", f"{a_seek:.9f}", "-i", str(src)]
                input_idx += 1
            else:
                a_in_idx = v_in_idx
                a_start, a_end = v_start, v_end

            if is_muted:
                graph.append(f"anullsrc=r={RATE}:cl=stereo,atrim=end_sample={samples},asetpts=N/SR/TB[a{i}]")
            else:
                fade = min(360, samples // 4)
                chain = [
                    f"[{a_in_idx}:a:0]aresample={RATE}:first_pts=0",
                    "aformat=sample_fmts=fltp:channel_layouts=stereo",
                    f"atrim=start_sample={round(a_start * RATE)}:end_sample={round(a_end * RATE)}",
                    "asetpts=N/SR/TB",
                    *tempo(speed),
                    f"volume={gain:.6f}dB",
                    f"apad=whole_len={samples}",
                    f"atrim=end_sample={samples}",
                    f"afade=t=in:ss=0:ns={fade}:curve=qsin",
                    f"afade=t=out:ss={samples - fade}:ns={fade}:curve=qsin",
                    f"asetpts=N/SR/TB[a{i}]",
                ]
                graph.append(",".join(chain))
            audio_pad_names.append(f"[a{i}]")

        clip_speaker = str(c.get("speaker", "") or "")
        add_cues(cues, c.get("subs", []), x, y, clip_tl_in, n, default_speaker=clip_speaker)

        clip_id = str(c.get("id") or f"S{i + 1:02d}")
        scene_id = str(c.get("scene_id") or "SC01")
        if scene_id != prev_scene_id:
            markers.append({
                "frame": clip_tl_in,
                "name": f"{scene_id} / {clip_id}",
                "note": f"Scene {scene_id} start",
            })
            prev_scene_id = scene_id
        if tr_in["type"] in XFADE_TRANSITION_MAP:
            markers.append({
                "frame": clip_tl_in,
                "name": f"Transition: {tr_in['type']}",
                "note": f"{tr_in['frames']}f {tr_in['type']} into {clip_id}",
            })

        clip_records.append({
            "index": i,
            "id": clip_id,
            "origin": c.get("origin"),
            "scene_id": scene_id,
            "source_path": str(v_path),
            "conformed_path": str(actual_v_path),
            "audio_source_path": str(src),
            "in_s": x,
            "out_s": y,
            "v_in_s": vx,
            "v_out_s": vy,
            "src_in_frames": round(vx * FPS),
            "src_out_frames": round(vy * FPS),
            "timeline_in_frames": clip_tl_in,
            "timeline_duration_frames": n,
            "speed": round(speed, 6),
            "gain": gain,
            "mute": is_muted,
            "subs": c.get("subs", []),
            "has_dialogue": c.get("has_dialogue"),
            "is_hero": bool(c.get("is_hero", False)),
            "transition_in": tr_in,
            "j_cut_s": j_cut_s,
            "l_cut_s": l_cut_s,
            "j_cut_frames": round(j_cut_s * FPS),
            "l_cut_frames": round(l_cut_s * FPS),
            "cdl": cdl_dict,
            "source_duration_s": duration,
        })

        if verbose:
            print(
                f"{i + 1:02d}  {src.name} [{x:.3f}, {y:.3f}) x{speed:.3f}  "
                f"{clip_tl_in:03d}–{clip_tl_in + n - 1:03d}  {clip_tl_in / FPS:.3f}–{(clip_tl_in + n) / FPS:.3f}s",
                flush=True,
            )
        offset = clip_tl_in + n

    if end_frames > 0 and end_slate_path is not None:
        inputs += ["-protocol_whitelist", "file", "-threads", "2", "-i", str(end_slate_path)]
        graph.append(
            f"[{input_idx}:v:0]trim=end_frame={end_frames},settb=1/{FPS},setpts=N,format=yuv420p[v_end]"
        )
        video_nodes.append(("v_end", end_frames, {"type": "cut", "frames": 0}))
        markers.append({"frame": offset, "name": "End Card", "note": str((eff_post.get("end_card") or {}).get("title", ""))})
        input_idx += 1

    # Assemble video timeline: fast single concat when all cuts, else batched concat + xfade
    has_xfade = any(tr["type"] in XFADE_TRANSITION_MAP for _, _, tr in video_nodes)
    if not has_xfade:
        graph.append(
            "".join(f"[{pad}]" for pad, _, _ in video_nodes)
            + f"concat=n={len(video_nodes)}:v=1:a=0,settb=1/{FPS},setpts=N[v_assembled]"
        )
    else:
        cur_pad, cur_len, _ = video_nodes[0]
        step = 0
        idx_v = 1
        while idx_v < len(video_nodes):
            # Batch consecutive hard cuts into one concat
            if video_nodes[idx_v][2]["type"] not in XFADE_TRANSITION_MAP:
                batch = [cur_pad]
                batch_len = cur_len
                while idx_v < len(video_nodes) and video_nodes[idx_v][2]["type"] not in XFADE_TRANSITION_MAP:
                    p, ln, _ = video_nodes[idx_v]
                    batch.append(p)
                    batch_len += ln
                    idx_v += 1
                next_pad = f"v_join_{step}"
                step += 1
                graph.append(
                    "".join(f"[{p}]" for p in batch)
                    + f"concat=n={len(batch)}:v=1:a=0,settb=1/{FPS},setpts=N[{next_pad}]"
                )
                cur_pad, cur_len = next_pad, batch_len
            else:
                p, ln, tr = video_nodes[idx_v]
                ov = tr["frames"]
                xf_name = XFADE_TRANSITION_MAP[tr["type"]]
                offset_s = (cur_len - ov) / FPS
                dur_s = ov / FPS
                next_pad = f"v_xf_{step}"
                step += 1
                graph.append(
                    f"[{cur_pad}][{p}]xfade=transition={xf_name}:duration={dur_s:.9f}:offset={offset_s:.9f},"
                    f"settb=1/{FPS},setpts=N[{next_pad}]"
                )
                cur_pad = next_pad
                cur_len = cur_len + ln - ov
                idx_v += 1
        graph.append(f"[{cur_pad}]settb=1/{FPS},setpts=N[v_assembled]")

    # Optional 12-bit optical film display prep (Pro-Mist + Halation + 3D LUT + edge optics + luma grain)
    opt_preset = eff_post.get("optical_preset")
    lut_path_str: str | None = None
    if opt_preset and opt_preset != "none" and _display_prep is not None:
        clean_veo = bool(eff_post.get("clean_veo", False))
        grain_str = eff_post.get("grain_strength")
        hal_str = eff_post.get("halation_strength")
        mask_idx = input_idx
        opt_fg, extra_in = _display_prep.build_optical_filtergraph_for_dims(
            w,
            h,
            opt_preset,
            letterbox_bar_px=letterbox_bar_px,
            clean_veo=clean_veo,
            grain_strength=float(grain_str) if grain_str is not None else None,
            halation_strength=float(hal_str) if hal_str is not None else None,
            in_label="v_assembled",
            mask_label=f"{mask_idx}:v",
            out_label="v_graded",
            mask_dir=stage_dir,
        )
        if extra_in:
            inputs += extra_in
            input_idx += 1
        graph.append(opt_fg)
        lut_path_str = str(_display_prep.lut_path_for_preset(opt_preset))
        final_v_pad = "v_graded"
    elif letterbox_bar_px > 0:
        graph.append(
            f"[v_assembled]drawbox=x=0:y=0:w=iw:h={letterbox_bar_px}:color=black:t=fill,"
            f"drawbox=x=0:y=ih-{letterbox_bar_px}:w=iw:h={letterbox_bar_px}:color=black:t=fill,"
            "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv[v_graded]"
        )
        final_v_pad = "v_graded"
    else:
        final_v_pad = "v_assembled"

    # Optional V2 shared non-subtitle graphic overlays (corner badge / intro lower-third)
    # Applied BEFORE split=2[clean][sub] so clean and burned masters share identical graphics.
    shared_overlays = list(eff_post.get("shared_overlays") or [])
    if shared_overlays:
        graph.append(f"[{final_v_pad}]settb=1/{FPS},setpts=N[v_pre_ov]")
        final_v_pad = "v_pre_ov"
    for ov_i, ov in enumerate(shared_overlays):
        ov_path = Path(str(ov["path"]))
        if not ov_path.is_absolute():
            ov_path = (base / ov_path).resolve(strict=True)
        ov_idx = input_idx
        # Single-frame RGBA PNG input (no -loop 1) + overlay repeatlast=1 terminates cleanly at exact final_total frames
        inputs += ["-protocol_whitelist", "file", "-i", str(ov_path)]
        input_idx += 1
        start_s = float(ov.get("start_s", 0.0) or 0.0)
        end_s = ov.get("end_s")
        enable_opt = f":enable='between(t,{start_s:.4f},{float(end_s):.4f})'" if end_s is not None else (
            f":enable='gte(t,{start_s:.4f})'" if start_s > 1e-4 else ""
        )
        next_ov_pad = f"v_ov_{ov_i}"
        graph.append(
            f"[{final_v_pad}][{ov_idx}:v:0]overlay=0:0:eof_action=repeat{enable_opt},"
            "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
            f"[{next_ov_pad}]"
        )
        final_v_pad = next_ov_pad

    graph.append(f"[{final_v_pad}]settb=1/{FPS},setpts=N,split=2[clean][sub]")
    graph.append("[sub]ass=lines.ass[burn]")

    # Audio branch: pre-encoded verified AAC (stream copy), external WAV, or legacy inline concat
    audio_copy_input_idx: int | None = None
    if use_external_audio:
        if audio_input_path is not None and audio_input_path.suffix.lower() in (".m4a", ".aac"):
            audio_copy_input_idx = input_idx
            inputs += ["-protocol_whitelist", "file", "-i", str(audio_input_path)]
            input_idx += 1
        elif audio_input_path is not None:
            a_ext_idx = input_idx
            inputs += ["-protocol_whitelist", "file", "-i", str(audio_input_path)]
            input_idx += 1
            graph.append(
                f"[{a_ext_idx}:a:0]aresample={RATE}:first_pts=0,"
                f"atrim=end_sample={final_total * RATE // FPS},asetpts=N/SR/TB,asplit=2[ac][ab]"
            )
        else:
            # --check / --test dry-run without pre-rendered external WAV
            graph.append(
                f"anullsrc=r={RATE}:cl=stereo,atrim=end_sample={final_total * RATE // FPS},"
                "asetpts=N/SR/TB,asplit=2[ac][ab]"
            )
    else:
        graph.append(
            "".join(audio_pad_names)
            + f"concat=n={len(audio_pad_names)}:v=0:a=1,"
            "alimiter=limit=0.79:attack=4:release=48:level=false:latency=1,"
            f"atrim=end_sample={final_total * RATE // FPS},asetpts=N/SR/TB,asplit=2[ac][ab]"
        )

    custom_caps = eff_post.get("custom_captions")
    if isinstance(custom_caps, dict) and "srt" in custom_caps and "ass" in custom_caps:
        srt = str(custom_caps["srt"])
        ass = str(custom_caps["ass"])
        subtitles_ir = list(custom_caps.get("subtitles") or [])
    else:
        srt, ass = captions(
            cues,
            final_total,
            style=sub_style,
            aspect_ratio=ar,
            letterbox_bar_px=letterbox_bar_px,
            out_height=h,
            font_override=eff_post.get("subtitle_font"),
        )

        sorted_cues = sorted(cues, key=lambda x: (x[0], x[1]))
        subtitles_ir = [
            {
                "index": idx,
                "start_s": round(a / FPS, 4),
                "end_s": round(b / FPS, 4),
                "text": line.replace("\r", "").strip(),
                "speaker": str(spk or ""),
            }
            for idx, (a, b, line, spk) in enumerate(sorted_cues, 1)
        ]

    return {
        "width": w,
        "height": h,
        "aspect_ratio": ar,
        "letterbox_bar_px": letterbox_bar_px,
        "total_frames": final_total,
        "editorial_frames": total,
        "title_frames": title_frames,
        "end_frames": end_frames,
        "inputs": inputs,
        "graph": ";\n".join(graph),
        "srt": srt,
        "ass": ass,
        "subtitles": subtitles_ir,
        "clip_records": clip_records,
        "markers": markers,
        "optical_preset": opt_preset if (opt_preset and opt_preset != "none") else None,
        "lut_path": lut_path_str,
        "audio_copy_input_idx": audio_copy_input_idx,
    }


def plan(
    edl,
    base,
    total,
    width=None,
    *,
    aspect_ratio=None,
    profile="legacy",
    post_cfg=None,
    color_report=None,
    stage_dir=None,
    use_external_audio=False,
):
    """Backward-compatible 5-tuple planning API returning (w, h, inputs, graph, (srt, ass))."""
    res = build_edit_plan(
        edl,
        base,
        total,
        width=width,
        aspect_ratio=aspect_ratio,
        profile=profile,
        post_cfg=post_cfg,
        color_report=color_report,
        stage_dir=stage_dir,
        use_external_audio=use_external_audio,
    )
    return res["width"], res["height"], res["inputs"], res["graph"], (res["srt"], res["ass"])


def verify(path, w, h, total):
    v, a, duration = inspect(path, True)
    require(
        (v["width"], v["height"], int(v["nb_read_frames"]), Fraction(v["avg_frame_rate"])) == (w, h, total, FPS),
        v,
    )
    require(a and a["channels"] == 2 and int(a["sample_rate"]) == RATE, a)
    require(
        all(abs(t - total / FPS) < .002 for t in (duration, float(a["duration"]), float(v["duration"]))),
        (v, a, duration),
    )
    require(
        v.get("color_space") == "bt709"
        and v.get("color_transfer") == "bt709"
        and v.get("color_primaries") == "bt709"
        and v.get("color_range") == "tv",
        f"Non-BT.709 color tags in {path.name}: {v}",
    )
    subprocess.run(
        [FF, "-nostdin", "-v", "error", "-xerror", "-threads", "3", "-i", path,
         "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        check=True,
    )
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"{path.name}  {w}x{h}  {total}f  {duration:.3f}s  BT.709/tv  SHA256 {digest}", flush=True)


def _build_edit_ir(
    *,
    name: str,
    profile: str,
    plan_res: dict[str, Any],
    post_cfg: dict[str, Any],
    outputs_map: dict[str, Any],
    cdl_path: Path | None,
    audio_report: dict[str, Any] | None,
    title_mp4_published: Path | None,
    end_mp4_published: Path | None,
) -> dict[str, Any]:
    """Build canonical flow_edit_ir.v1 JSON document for NLE round-trip & QC."""
    fps = FPS
    total_frames = plan_res["total_frames"]
    clips_ir: list[dict[str, Any]] = []

    lufs_by_idx: dict[int, dict[str, Any]] = {}
    if audio_report and isinstance(audio_report.get("per_clip_lufs"), list):
        for row in audio_report["per_clip_lufs"]:
            lufs_by_idx[int(row["index"])] = row

    idx_out = 0
    if plan_res["title_frames"] > 0 and title_mp4_published is not None:
        tf = plan_res["title_frames"]
        clips_ir.append({
            "index": idx_out,
            "id": "TITLE_CARD",
            "scene_id": "SLATE",
            "source_path": str(title_mp4_published),
            "conformed_path": str(title_mp4_published),
            "src_in_frames": 0,
            "src_out_frames": tf,
            "timeline_in_frames": 0,
            "timeline_duration_frames": tf,
            "speed": 1.0,
            "transition_in": {"type": "cut", "frames": 0},
            "j_cut_frames": 0,
            "l_cut_frames": 0,
            "cdl": {"slope": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "saturation": 1.0},
            "raw_lufs": None,
            "leveled_lufs": None,
        })
        idx_out += 1

    # Audio report clips include title_card slot if present (offset index)
    audio_idx_offset = 1 if (plan_res["title_frames"] > 0 and title_mp4_published is not None) else 0
    recs = plan_res["clip_records"]
    # Compute contiguous NLE spine windows when xfade transitions overlap adjacent clips:
    # split each overlap D into pre_trim = D // 2 (tail of prev) and post_trim = D - pre_trim (head of cur)
    # so FCPXML spine, OTIO V1, EDL, and JianYing stay strictly contiguous with sum == total_frames.
    for pos, c in enumerate(recs):
        lufs_row = lufs_by_idx.get(c["index"] + audio_idx_offset, {})
        tr_in = c["transition_in"]
        ov_in = tr_in["frames"] if tr_in["type"] in XFADE_TRANSITION_MAP else 0
        ov_out = 0
        if pos + 1 < len(recs):
            tr_next = recs[pos + 1]["transition_in"]
            if tr_next["type"] in XFADE_TRANSITION_MAP:
                ov_out = tr_next["frames"]

        head_trim = ov_in - (ov_in // 2)  # matches prev clip's tail_trim = ov_in // 2
        tail_trim = ov_out // 2
        spine_in = c["timeline_in_frames"] + head_trim
        spine_dur = c["timeline_duration_frames"] - head_trim - tail_trim
        src_in_f = c["src_in_frames"] + round(head_trim * c["speed"])
        src_out_f = max(src_in_f + 1, c["src_out_frames"] - round(tail_trim * c["speed"]))

        clips_ir.append({
            "index": idx_out,
            "id": c["id"],
            **({"origin": c["origin"]} if c.get("origin") else {}),
            "scene_id": c["scene_id"],
            "source_path": c["source_path"],
            "conformed_path": c["conformed_path"],
            "src_in_frames": src_in_f,
            "src_out_frames": src_out_f,
            "timeline_in_frames": spine_in,
            "timeline_duration_frames": spine_dur,
            "speed": c["speed"],
            "transition_in": tr_in,
            "j_cut_frames": lufs_row.get("j_cut_frames", c["j_cut_frames"]),
            "l_cut_frames": lufs_row.get("l_cut_frames", c["l_cut_frames"]),
            "cdl": c["cdl"],
            "raw_lufs": lufs_row.get("raw_lufs"),
            "leveled_lufs": lufs_row.get("leveled_lufs"),
        })
        idx_out += 1

    if plan_res["end_frames"] > 0 and end_mp4_published is not None:
        ef = plan_res["end_frames"]
        clips_ir.append({
            "index": idx_out,
            "id": "END_CARD",
            "scene_id": "SLATE",
            "source_path": str(end_mp4_published),
            "conformed_path": str(end_mp4_published),
            "src_in_frames": 0,
            "src_out_frames": ef,
            "timeline_in_frames": total_frames - ef,
            "timeline_duration_frames": ef,
            "speed": 1.0,
            "transition_in": {"type": "cut", "frames": 0},
            "j_cut_frames": 0,
            "l_cut_frames": 0,
            "cdl": {"slope": [1.0, 1.0, 1.0], "offset": [0.0, 0.0, 0.0], "power": [1.0, 1.0, 1.0], "saturation": 1.0},
            "raw_lufs": None,
            "leveled_lufs": None,
        })

    # Rewrite audio_events paths from temp stage to final published stem paths
    audio_events: list[dict[str, Any]] = []
    if audio_report:
        stem_by_name = {
            "A1_dialogue.wav": outputs_map["stems"]["A1_dialogue"],
            "A2_sfx.wav": outputs_map["stems"]["A2_sfx"],
            "A3_roomtone.wav": outputs_map["stems"]["A3_roomtone"],
            "A4_music.wav": outputs_map["stems"]["A4_music"],
        }
        for ev in audio_report.get("audio_events", []):
            ev_copy = dict(ev)
            bname = Path(ev_copy["path"]).name
            if bname in stem_by_name:
                ev_copy["path"] = stem_by_name[bname]
            audio_events.append(ev_copy)

    audio_vacuums_pairs: list[list[float]] = []
    if audio_report:
        seen_vac: set[tuple[float, float]] = set()
        for v in audio_report.get("audio_vacuums", []):
            key = (float(v["start_s"]), float(v["end_s"]))
            if key not in seen_vac:
                seen_vac.add(key)
                audio_vacuums_pairs.append([key[0], key[1]])

    return {
        "schema_version": "flow_edit_ir.v1",
        "project_name": name,
        "fps": fps,
        "width": plan_res["width"],
        "height": plan_res["height"],
        "aspect_ratio": plan_res["aspect_ratio"],
        "total_frames": total_frames,
        "duration_s": round(total_frames / fps, 6),
        "profile": profile,
        "optical_preset": plan_res["optical_preset"],
        "lut_path": plan_res["lut_path"],
        "cdl_path": str(cdl_path) if cdl_path else None,
        "audio_profile": audio_report["audio_profile"] if audio_report else post_cfg.get("audio_profile"),
        "target_lufs": audio_report["target_lufs"] if audio_report else None,
        "target_tp_dbtp": audio_report["target_tp_dbtp"] if audio_report else None,
        "ebur128": (
            audio_report.get("aac_ebur128") or audio_report["ebur128"]
            if audio_report
            else None
        ),
        "ebur128_wav": audio_report["ebur128"] if audio_report else None,
        "audio_vacuums": audio_vacuums_pairs,
        "outputs": outputs_map,
        "clips": clips_ir,
        "audio_events": audio_events,
        "subtitles": plan_res["subtitles"],
        "markers": plan_res["markers"],
        **({"v2_audio": audio_report["v2_audio"]} if audio_report and audio_report.get("v2_audio") else {}),
    }


def conform(
    timeline,
    out_dir,
    *,
    name=NAME,
    width=None,
    frames=None,
    duration=None,
    check=False,
    test=False,
    profile=None,
    aspect=None,
    optical_preset=None,
    audio_profile=None,
    subtitle_style=None,
    emit_ir=False,
    prepared_edl=None,
    hook_report=None,
):
    base_outputs = [] if check or test else destinations(out_dir, name)
    timeline = timeline.resolve(strict=True)
    # Keep the original timeline directory for relative music, graphics and SFX.
    edl = prepared_edl if prepared_edl is not None else json.loads(timeline.read_text(encoding="utf-8-sig"))
    require(isinstance(edl, dict), "Expected a JSON object")

    has_post_cfg = isinstance(edl.get("post"), dict) and bool(edl["post"])
    eff_profile = profile or ("pro" if has_post_cfg else "legacy")
    require(eff_profile in ("legacy", "pro"), f"Unsupported profile {eff_profile!r}")

    w_prev, h_prev, ar_prev, _ = resolve_dimensions(edl, width=width, aspect_ratio=aspect)
    post_cfg = _merge_pro_post_config(
        edl,
        profile=eff_profile,
        aspect_ratio=ar_prev,
        optical_preset=optical_preset,
        audio_profile=audio_profile,
        subtitle_style=subtitle_style,
    )

    total = target_frames(edl, frames, duration)
    title_frames = _resolve_slate_frames(post_cfg.get("title_card"), "post.title_card")
    end_frames = _resolve_slate_frames(post_cfg.get("end_card"), "post.end_card")
    use_pro_audio = bool(
        eff_profile == "pro"
        or post_cfg.get("audio_profile")
        or post_cfg.get("bgm")
        or post_cfg.get("sfx")
        or post_cfg.get("audio_vacuum")
        or (post_cfg.get("room_tone") not in (None, False))
        or any(
            isinstance(c, dict)
            and (
                c.get("j_cut_s")
                or c.get("l_cut_s")
                or (c.get("transition_in") not in (None, "cut")
                    and not (isinstance(c.get("transition_in"), dict) and c["transition_in"].get("type") in ("cut", "fade_in")))
            )
            for c in edl.get("clips", [])
        )
    )
    want_ir = bool(eff_profile == "pro" or emit_ir or use_pro_audio)

    # Pre-check extra sidecar destinations before doing expensive work
    directory = out_dir.resolve()
    stems_dir = directory / f"{name}-stems"
    extra_dests: list[Path] = []
    ass_dst = directory / f"{name}.ass"
    ir_dst = directory / f"{name}.edit_ir.json"
    cdl_dst = directory / f"{name}.cdl"
    want_color_match = bool(post_cfg.get("color_match")) and post_cfg.get("color_match") != "none"

    if not (check or test):
        if want_ir:
            extra_dests.extend([ass_dst, ir_dst])
        if want_color_match:
            extra_dests.append(cdl_dst)
        if use_pro_audio:
            for sname in ("A1_dialogue.wav", "A2_sfx.wav", "A3_roomtone.wav", "A4_music.wav", "me_mix.wav", "master_mix.wav"):
                extra_dests.append(stems_dir / sname)
        if title_frames > 0:
            extra_dests.append(stems_dir / "title_card.mp4")
        if end_frames > 0:
            extra_dests.append(stems_dir / "end_card.mp4")
        check_extra_destinations(extra_dests)

    if check:
        plan_res = build_edit_plan(
            edl,
            timeline.parent,
            total,
            width=width,
            aspect_ratio=ar_prev,
            profile=eff_profile,
            post_cfg=post_cfg,
            use_external_audio=use_pro_audio,
            title_frames=title_frames,
            end_frames=end_frames,
        )
        print(
            f"OK  {plan_res['width']}x{plan_res['height']}  {plan_res['total_frames']} frames  "
            f"{plan_res['total_frames'] / FPS:.3f}s  ({plan_res['aspect_ratio']})  profile={eff_profile}"
        )
        return

    if not test:
        directory.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="flow-", dir=None if test else directory) as tmp:
        stage = Path(tmp)

        # Preliminary lightweight plan to resolve & validate clip paths before color/audio passes
        pre_plan = build_edit_plan(
            edl,
            timeline.parent,
            total,
            width=width,
            aspect_ratio=ar_prev,
            profile=eff_profile,
            post_cfg=post_cfg,
            use_external_audio=use_pro_audio,
            title_frames=title_frames,
            end_frames=end_frames,
            verbose=False,
        )

        # Optional RTX-VSR upscale (opt-in only, before optical prep)
        vsr_map: dict[Path, Path] = {}
        vsr_cfg = post_cfg.get("upscale_vsr")
        if not test and vsr_cfg and (vsr_cfg is True or (isinstance(vsr_cfg, dict) and vsr_cfg.get("enabled", True))):
            require(_color_engine is not None, "upscale_vsr requires post_color.py")
            vsr_scale = float(vsr_cfg.get("scale", 1.5)) if isinstance(vsr_cfg, dict) else 1.5
            vsr_qual = str(vsr_cfg.get("quality", "ULTRA")) if isinstance(vsr_cfg, dict) else "ULTRA"
            vsr_dir = stage / "vsr_cache"
            vsr_dir.mkdir(parents=True, exist_ok=True)
            for idx_u, unique_src in enumerate(dict.fromkeys(Path(r["source_path"]) for r in pre_plan["clip_records"])):
                out_v = vsr_dir / f"vsr_{idx_u:02d}_{unique_src.stem}.mp4"
                _color_engine.upscale_clip_vsr(unique_src, out_v, scale=vsr_scale, quality=vsr_qual)
                vsr_map[unique_src] = out_v

        # Optional linear-light scene auto-color matching (ASC CDL)
        color_report = None
        cdl_stage_path: Path | None = None
        if want_color_match and _color_engine is not None:
            cm_cfg = post_cfg.get("color_match")
            hero_policy = "median"
            target_black = 0.045
            if isinstance(cm_cfg, dict):
                hero_policy = str(cm_cfg.get("hero_policy", "median"))
                target_black = float(cm_cfg.get("target_black_p05", 0.045))
            color_specs = [
                {
                    "id": r["id"],
                    "path": str(vsr_map.get(Path(r["source_path"]), Path(r["source_path"]))),
                    "in_s": r["v_in_s"],
                    "out_s": r["v_out_s"],
                    "scene_id": r["scene_id"],
                    "is_hero": r["is_hero"],
                }
                for r in pre_plan["clip_records"]
            ]
            color_report = _color_engine.analyze_sequence_color(
                color_specs,
                hero_policy=hero_policy,
                target_black_p05=target_black,
            )
            cdl_stage_path = stage / f"{name}.cdl"
            _color_engine.write_asc_cdl(color_report, cdl_stage_path)

        # Optional deterministic PIL Title Card / Brand End-Card slates
        title_stage_mp4: Path | None = None
        end_stage_mp4: Path | None = None
        if title_frames > 0:
            tc_spec = post_cfg["title_card"]
            tc_png = _render_slate_png(tc_spec, pre_plan["width"], pre_plan["height"], stage / "title_card.png", timeline.parent)
            title_stage_mp4 = _render_slate_mp4(tc_png, stage / "title_card.mp4", title_frames, int(tc_spec.get("fade_frames", 10)))
        if end_frames > 0:
            ec_spec = post_cfg["end_card"]
            ec_png = _render_slate_png(ec_spec, pre_plan["width"], pre_plan["height"], stage / "end_card.png", timeline.parent)
            end_stage_mp4 = _render_slate_mp4(ec_png, stage / "end_card.mp4", end_frames, int(ec_spec.get("fade_frames", 10)))

        # Optional Murch 4-stem commercial audio post
        audio_report = None
        master_wav_stage: Path | None = None
        stems_stage_dir = stage / f"{name}-stems"
        if use_pro_audio and not test:
            require(_audio_post is not None, "Pro audio post requires post_audio.py")
            audio_clips: list[dict[str, Any]] = []
            if title_frames > 0 and title_stage_mp4 is not None:
                audio_clips.append({
                    "id": "TITLE_CARD",
                    "src": str(title_stage_mp4),
                    "in": 0.0,
                    "out": title_frames / FPS,
                    "frames": title_frames,
                    "timeline_in_frames": 0,
                    "mute": True,
                })
            for r in pre_plan["clip_records"]:
                raw_c = edl["clips"][r["index"]]
                audio_clips.append({
                    "id": r["id"],
                    "scene_id": r["scene_id"],
                    "src": r["audio_source_path"],
                    "in": r["in_s"],
                    "out": r["out_s"],
                    "frames": r["timeline_duration_frames"],
                    "timeline_in_frames": r["timeline_in_frames"],
                    "speed": r["speed"],
                    "gain": r["gain"],
                    "mute": r["mute"],
                    "j_cut_s": r["j_cut_s"],
                    "l_cut_s": r["l_cut_s"],
                    "subs": r["subs"],
                    "has_dialogue": r["has_dialogue"],
                    "source_duration_s": r["source_duration_s"],
                    "pan": raw_c.get("pan", 0.0),
                    "reverb_preset": raw_c.get("reverb_preset", "none"),
                    "reverb_wet": raw_c.get("reverb_wet", 0.0),
                    "hdemucs": raw_c.get("hdemucs", False),
                    "dereverb": raw_c.get("dereverb", False),
                })
            if end_frames > 0 and end_stage_mp4 is not None:
                audio_clips.append({
                    "id": "END_CARD",
                    "src": str(end_stage_mp4),
                    "in": 0.0,
                    "out": end_frames / FPS,
                    "frames": end_frames,
                    "timeline_in_frames": pre_plan["total_frames"] - end_frames,
                    "mute": True,
                })
            audio_cfg = dict(post_cfg)
            audio_cfg["base_dir"] = str(timeline.parent)
            audio_cfg["fps"] = FPS
            audio_cfg["total_frames"] = pre_plan["total_frames"]
            if not audio_cfg.get("audio_profile"):
                audio_cfg["audio_profile"] = "commercial_web"
            audio_report = _audio_post.mix_commercial_audio(
                audio_clips,
                audio_cfg,
                stems_stage_dir,
                str(FF),
                str(PROBE),
                hook_report=hook_report,
            )
            master_wav_stage = Path(audio_report["master_mix"])
            # Pre-encode 320k AAC with closed-loop True-Peak guard (<= target_tp_dbtp)
            # and stream-copy identically into master.mp4 and clean.mp4!
            aac_stage = stage / "master_audio.m4a"
            aac_res = _audio_post.encode_verified_aac(
                str(FF),
                master_wav_stage,
                aac_stage,
                target_lufs=audio_report["target_lufs"],
                target_tp_dbtp=audio_report["target_tp_dbtp"],
                bitrate=str(post_cfg.get("aac_bitrate", "320k")),
                total_samples=audio_report["total_samples"],
            )
            audio_report["aac_encode"] = aac_res
            audio_report["aac_ebur128"] = aac_res["ebur128"]
            audio_delivery_stage: Path | None = aac_stage
        else:
            audio_delivery_stage = master_wav_stage

        # Final render filtergraph (with CDL, optical prep, slates, and verified AAC/audio)
        final_plan = build_edit_plan(
            edl,
            timeline.parent,
            total,
            width=width,
            aspect_ratio=ar_prev,
            profile=eff_profile,
            post_cfg=post_cfg,
            color_report=color_report,
            stage_dir=stage,
            use_external_audio=use_pro_audio,
            vsr_map=vsr_map,
            title_slate_path=title_stage_mp4,
            end_slate_path=end_stage_mp4,
            title_frames=title_frames,
            end_frames=end_frames,
            audio_input_path=audio_delivery_stage,
        )

        w, h = final_plan["width"], final_plan["height"]
        final_total = final_plan["total_frames"]
        tracks, graph = final_plan["inputs"], final_plan["graph"]
        srt, ass = final_plan["srt"], final_plan["ass"]

        (stage / "lines.ass").write_text(ass, encoding="utf-8-sig")
        cmd = [
            FF, "-nostdin", "-hide_banner", "-n", "-v", "error", "-xerror",
            "-filter_complex_threads", "3", *tracks,
        ]
        # Use a file for long timelines to stay below the Windows command-line limit.
        if len(graph) > 16000:
            (stage / "graph.txt").write_text(graph, encoding="utf8")
            cmd += ["-/filter_complex", "graph.txt"]
        else:
            cmd += ["-filter_complex", graph]

        if test:
            progress = subprocess.check_output(
                cmd + ["-progress", "pipe:1", "-map", "[clean]", "-map", "[ac]",
                       "-map", "[burn]", "-map", "[ab]", "-f", "null", "-"],
                cwd=stage,
            )
            summary = dict(x.split("=", 1) for x in progress.decode().splitlines() if "=" in x)
            require(
                int(summary["frame"]) == final_total and abs(int(summary["out_time_us"]) - final_total * 1e6 / FPS) <= 1,
                summary,
            )
            print(f'CPU test OK  {summary["frame"]} frames  {summary["out_time"]}')
            return

        files = [stage / path.name for path in base_outputs]
        files[2].write_text(srt, encoding="utf-8-sig")
        audio_copy_idx = final_plan.get("audio_copy_input_idx")
        for path, video, audio in ((files[0], "burn", "ab"), (files[1], "clean", "ac")):
            if audio_copy_idx is not None:
                audio_map_args = ["-map", f"{audio_copy_idx}:a:0", "-c:a", "copy"]
            else:
                audio_map_args = ["-map", f"[{audio}]", "-c:a", "aac", "-b:a", "192k", "-ar", str(RATE), "-ac", "2"]
            cmd += [
                "-map", f"[{video}]", *audio_map_args,
                "-c:v", "libx264", "-threads", "4", "-crf", "15", "-preset", "medium",
                "-pix_fmt", "yuv420p", *BT709_ENCODE_ARGS,
                "-r", str(FPS), "-fps_mode", "cfr",
                "-movflags", "+faststart",
                "-metadata", f"title={name}", "-metadata:s:a:0", "language=zho",
                path,
            ]
        subprocess.run(cmd, cwd=stage, check=True)
        for path in files[:2]:
            verify(path, w, h, final_total)

        # Assemble complete atomic publish lists
        stage_files = list(files)
        pub_outputs = list(base_outputs)

        if want_ir:
            ass_stage = stage / ass_dst.name
            ass_stage.write_text(ass, encoding="utf-8-sig")
            stage_files.append(ass_stage)
            pub_outputs.append(ass_dst)

        if cdl_stage_path is not None:
            stage_files.append(cdl_stage_path)
            pub_outputs.append(cdl_dst)

        pub_stems_map: dict[str, str] = {}
        pub_master_wav: str | None = None
        pub_me_wav: str | None = None
        if use_pro_audio and audio_report is not None:
            for key, s_path_str in audio_report["stems"].items():
                sp = Path(s_path_str)
                dp = stems_dir / sp.name
                stage_files.append(sp)
                pub_outputs.append(dp)
                pub_stems_map[key] = str(dp)
            me_sp = Path(audio_report["me_mix"])
            me_dp = stems_dir / me_sp.name
            stage_files.append(me_sp)
            pub_outputs.append(me_dp)
            pub_me_wav = str(me_dp)

            mm_sp = Path(audio_report["master_mix"])
            mm_dp = stems_dir / mm_sp.name
            stage_files.append(mm_sp)
            pub_outputs.append(mm_dp)
            pub_master_wav = str(mm_dp)

        title_pub: Path | None = None
        end_pub: Path | None = None
        if title_stage_mp4 is not None:
            title_pub = stems_dir / "title_card.mp4"
            stage_files.append(title_stage_mp4)
            pub_outputs.append(title_pub)
        if end_stage_mp4 is not None:
            end_pub = stems_dir / "end_card.mp4"
            stage_files.append(end_stage_mp4)
            pub_outputs.append(end_pub)

        if want_ir:
            # Render inputs live in the temporary stage. Retain the exact upscaled
            # files referenced by the edit so NLEs never silently fall back to raw.
            if vsr_map:
                published_vsr = {}
                for original, staged in vsr_map.items():
                    dest = directory / f"{name}-vsr" / staged.name
                    stage_files.append(staged)
                    pub_outputs.append(dest)
                    published_vsr[original] = dest
                for record in final_plan["clip_records"]:
                    record["conformed_path"] = str(published_vsr[Path(record["source_path"])])
            outputs_map = {
                "master_mp4": str(base_outputs[0]),
                "clean_mp4": str(base_outputs[1]),
                "srt_path": str(base_outputs[2]),
                "ass_path": str(ass_dst),
                "master_wav": pub_master_wav,
                "me_wav": pub_me_wav,
                "stems": pub_stems_map,
            }
            ir_doc = _build_edit_ir(
                name=name,
                profile=eff_profile,
                plan_res=final_plan,
                post_cfg=post_cfg,
                outputs_map=outputs_map,
                cdl_path=cdl_dst if cdl_stage_path is not None else None,
                audio_report=audio_report,
                title_mp4_published=title_pub,
                end_mp4_published=end_pub,
            )
            ir_stage = stage / ir_dst.name
            ir_stage.write_text(json.dumps(ir_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            stage_files.append(ir_stage)
            pub_outputs.append(ir_dst)

        publish(stage_files, pub_outputs)
        print("Saved", directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("timeline", type=Path, help="Path to the timeline JSON")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    parser.add_argument("--name", default=NAME, help=f"Output stem (default {NAME})")
    parser.add_argument("--width", type=int, help="Override output width (multiple of 18 for 9:16; even for other aspects)")
    parser.add_argument("--aspect", choices=SUPPORTED_ASPECTS, default=None, help="Override output aspect ratio")
    parser.add_argument("--profile", choices=("legacy", "pro"), default=None,
                        help="Editorial/post profile: 'legacy' (default without post{}) or 'pro' (BT.709 + CDL + 12-bit optics + 4-stem R128 + safe-zone subs + edit_ir.json)")
    parser.add_argument("--optical-preset", default=None,
                        help="Override 12-bit optical preset (e.g. commercial_warm_lifestyle, commercial_clean_luxury, kodak2383_restrained, none)")
    parser.add_argument("--audio-profile", default=None,
                        choices=("commercial_web", "cinema_streaming", "broadcast_cn_us", "broadcast_eu"),
                        help="Override EBU R128 loudness profile")
    parser.add_argument("--subtitle-style", default=None, choices=SUPPORTED_SUBTITLE_STYLES,
                        help="Override ASS subtitle typography & safe-zone preset")
    parser.add_argument("--emit-ir", action="store_true", help="Emit <stem>.edit_ir.json even in legacy mode")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--frames", type=int, help="Override total_frames, default 720")
    length.add_argument("--duration", type=float, help="Override target duration in seconds, aligned to 24 fps")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Validate timeline and source metadata")
    modes.add_argument("--test", action="store_true", help="Run both filter paths to null, without publishing files")
    args = parser.parse_args(argv)
    try:
        conform(**vars(args))
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
