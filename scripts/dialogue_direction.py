"""Shared dialogue direction for H3 and Google Flow. Pure local text processing."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

LIBRARY = Path(__file__).resolve().parents[1] / "knowledge" / "dialogue.json"
H3_LINE = re.compile(r"<d>\s*\[[^\]\n]+\]\s*([^<>]+?)\s*</d>")
FLOW_LINE = re.compile(r'“([^“”\n]+)”|"([^"\n]+)"')
DIRECTIVE = re.compile(r"(?im)^[ \t]*@performance\b([^\r\n]*)\r?\n?")
HEADERS = ("integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:")


def library():
    return _library(LIBRARY.read_bytes())


@lru_cache(maxsize=1)
def _library(data):
    book = json.loads(data.decode("utf-8-sig"))
    if book["version"] != 1:
        raise ValueError("Unsupported dialogue knowledge version")
    for key, rule in book["rules"].items():
        if not rule["sources"] or set(rule["sources"]) - set(book["sources"]):
            raise ValueError(f"Missing source for {key}")
    return book


def _text(value, field):
    if (not isinstance(value, str) or not value.strip()
            or re.search(r'[<>"“”\x00-\x1f]|@performance', value, re.I)
            or any(tag in value for tag in HEADERS)):
        raise ValueError(f"performance.{field} must be a single direction without quotes or tags")
    return value.strip()


def _fields(obj, allowed, name):
    if not isinstance(obj, dict) or set(obj) - allowed:
        raise ValueError(f"Invalid {name}. Allowed fields: {', '.join(sorted(allowed))}")


def direct(card, lines):
    """Return a non-spoken direction and a local listening sheet, never a replacement line."""
    if not lines or not all(x.strip() for x in lines):
        raise ValueError("performance needs spoken lines in dialogue tags or paired quotes")
    if isinstance(card, str):
        card = {"profile": card}
    _fields(card, {"profile", "relationship", "action", "turns"}, "performance")
    book = library()
    name = _text(card.get("profile", "natural"), "profile")
    if name not in book["profiles"]:
        raise ValueError(f"Unknown performance profile {name!r}. Choose {', '.join(book['profiles'])}")
    profile = book["profiles"][name]
    rules = book["rules"]
    turns = card.get("turns")
    if "turns" in card and (not isinstance(turns, list) or len(turns) != len(lines)):
        raise ValueError(f"performance.turns must match the {len(lines)} spoken lines in order")

    parts = []
    for field, label in (("relationship", "Relationship"), ("action", "Ongoing action")):
        if field in card:
            parts.append(f"{label}: {_text(card[field], field)}.")
    parts.append(profile["direction"])
    parts.extend(rule["direction"] for key, rule in rules.items()
                 if "direction" in rule and (key != "response" or len(lines) > 1))
    if len(lines) == 1:
        parts.append("Only one voice. Finish the line once and hold the reaction.")
    prompts = []
    for i, turn in enumerate(turns or []):
        _fields(turn, {"speaker", "cue", "aim", "stress", "voice"}, f"turn {i+1}")
        speaker = _text(turn.get("speaker"), "speaker")
        hints = []
        for key, label in (("cue", "cue"), ("aim", "intention"), ("voice", "delivery")):
            if key in turn:
                hints.append(f"{label}: {_text(turn[key], key)}")
        if "stress" in turn:
            word = _text(turn["stress"], "stress")
            if word not in lines[i]:
                raise ValueError(f"Turn {i+1}: stress must occur in the spoken line")
            hints.append(f"light emphasis on {word}")
        prompts.append(f"Turn {i+1} ({speaker})" + (", " + ", ".join(hints) if hints else "") + ".")
    parts.extend(prompts)
    notes = {
        "version": book["version"], "profile": name, "label": profile["label"],
        "line_count": len(lines), "focus": profile["check"],
        "checks": {key: rule["review"] for key, rule in rules.items()},
        "turns": turns or [],
    }
    return " ".join(parts), notes


def h3_prompt(text):
    """Expand one local directive. Old files pass through byte for byte."""
    markers = list(DIRECTIVE.finditer(text))
    if not markers:
        return text, None
    if len(markers) != 1:
        raise ValueError("Use exactly one @performance directive")
    raw = markers[0].group(1).strip()
    card = json.loads(raw) if raw.startswith("{") else raw
    clean = DIRECTIVE.sub("", text)
    if any(clean.count(tag) != 1 for tag in HEADERS):
        raise ValueError("@performance requires the three H3 sections")
    a, b, c = (clean.index(tag) for tag in HEADERS)
    if not a < b < c or markers[0].start() > b or "<d>" in text[:markers[0].start()]:
        raise ValueError("Place @performance on its own line before the first H3 dialogue tag")
    lines = H3_LINE.findall(clean[a:b])
    if clean.count("<d>") != len(lines) or clean.count("</d>") != len(lines):
        raise ValueError("Invalid H3 dialogue tags or dialogue outside the description")
    hints, sheet = direct(card, lines)
    # Keep all speaker labels and every native audio/music instruction untouched.
    return clean[:b].rstrip() + " " + hints + "\n\n" + clean[b:], sheet


def flow_shot(shot, default=None):
    """Resolve a workflow default only on identified dialogue, never on silent inserts."""
    explicit = "performance" in shot
    card = shot.get("performance", default)
    if card is None or card is False:
        return shot
    if shot.get("has_dialogue") is False:
        if explicit:
            raise ValueError("performance conflicts with has_dialogue=false")
        return shot
    if not explicit and shot.get("has_dialogue") is not True:
        return shot
    prompt = shot.get("prompt", "")
    lines = [a or b for a, b in FLOW_LINE.findall(prompt)]
    if re.search(r'["“”]', FLOW_LINE.sub("", prompt)):
        raise ValueError("Unpaired or nested quotes in Flow performance dialogue")
    hints, sheet = direct(card, lines)
    out = dict(shot)
    # The compiled shot carries a frozen sheet instead of a live directive.
    out.pop("performance", None)
    out["performance_review"] = sheet
    out["prompt"] = prompt.rstrip() + " " + hints + " Speak only the quoted lines once, in order."
    out["check"] = " ".join(x for x in (shot.get("check"), sheet["focus"]) if x)
    return out
