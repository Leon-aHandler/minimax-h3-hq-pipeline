"""Local, optional film direction shared by the two native prompt compilers."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

from dialogue_direction import HEADERS

LIBRARY = Path(__file__).resolve().parents[1] / "knowledge" / "film_v2.json"
FIELDS = {"structure": "structures", "opening": "openings", "beat": "beats",
          "staging": "staging", "camera": "camera", "benchmark": "benchmarks"}
EPISODE_STAGES = {"opening": "开场设计", "motive": "人物动机", "emotion": "情绪变化",
                  "setup": "反转铺垫", "ending": "单集结尾"}
MARKER = re.compile(r"(?im)^[ \t]*@film\b([^\r\n]*)\r?\n?")
UNSAFE = re.compile(r'[<>"“”@\[\]\x00-\x1f\u2028\u2029]|' + "|".join(HEADERS), re.I)


def episode_checks(item, key):
    """Keep legacy title-only benchmarks intact and order episode questions consistently."""
    if "checks_by_stage" not in item:
        return []
    questions = item["checks_by_stage"]
    if (not isinstance(questions, dict) or questions.keys() != EPISODE_STAGES.keys()
            or any(not isinstance(q, str) or not q.strip() or len(q.splitlines()) != 1
                   for q in questions.values())):
        raise ValueError(f"Invalid benchmarks.{key}.checks_by_stage, expected one question per stage: "
                         + ", ".join(EPISODE_STAGES))
    return [f"{label} · {questions[stage].strip()}" for stage, label in EPISODE_STAGES.items()]


def library():
    return _library(LIBRARY.read_bytes())


@lru_cache(maxsize=1)
def _library(data):
    book = json.loads(data.decode("utf-8-sig"))
    if book["version"] != 2:
        raise ValueError("Unsupported film library version")
    for section in FIELDS.values():
        for key, item in book[section].items():
            if not item["sources"] or set(item["sources"]) - book["sources"].keys():
                raise ValueError(f"Unresolved film source in {section}.{key}")
            if section == "structures" and (not item["beats"] or set(item["beats"]) - book["beats"].keys()):
                raise ValueError(f"Unresolved beats in structure {key}")
            if section == "benchmarks":
                episode_checks(item, key)
    return book


def direct(card):
    """Return visible direction and a separate, local-only review sheet."""
    if not isinstance(card, dict):
        raise ValueError("film must be a JSON object")
    unknown = card.keys() - FIELDS.keys() - {"action"}
    if unknown:
        raise ValueError(f"Unknown film fields: {sorted(unknown)}")
    book = library()
    hints, checks, sources = [], [], []
    sheet = {"version": book["version"], "reviewed": book["reviewed"]}
    for field, section in FIELDS.items():
        key = card.get(field)
        if field in ("opening", "benchmark") and key is None:
            continue
        if not isinstance(key, str) or key not in book[section]:
            raise ValueError(f"Missing or unknown film {field}: {key!r}")
        sheet[field] = key
        item = book[section][key]
        if field != "benchmark":
            hints.append(item["direction"])
        else:
            checks.extend(episode_checks(item, key))
        checks.append(f"{item['label']} · {item['check']}")
        sources.extend(item["sources"])
    if card["beat"] not in book["structures"][card["structure"]]["beats"]:
        raise ValueError("Film beat is outside the chosen structure")
    if "action" in card:
        action = card["action"]
        if not isinstance(action, str) or not action.strip() or UNSAFE.search(action):
            raise ValueError("film.action must be one plain, unquoted visual action")
        hints.append(action.strip())
        sheet["action"] = action.strip()
    sheet.update(checks=checks, sources=list(dict.fromkeys(sources)))
    return " ".join(hints), sheet


def h3_direction(text):
    """Consume one leading @film line, preserving native dialogue and sound sections."""
    markers = list(MARKER.finditer(text))
    if not markers:
        return text, None
    if len(markers) != 1 or text[:markers[0].start()].strip("\ufeff \t\r\n"):
        raise ValueError("Place one @film JSON line before @performance and the H3 prompt")
    hints, sheet = direct(json.loads(markers[0].group(1)))
    clean = text[markers[0].end():]
    if any(clean.count(tag) != 1 for tag in HEADERS):
        raise ValueError("@film requires the three H3 sections")
    a, b, c = (clean.index(tag) for tag in HEADERS)
    if not a < b < c or not clean[a + len(HEADERS[0]):b].strip():
        raise ValueError("Invalid H3 description or section order")
    return clean[:b].rstrip() + " " + hints + "\n\n" + clean[b:], sheet


def flow_direction(shot, default=None):
    """Merge workflow defaults once, leaving the input workflow untouched."""
    if "film_review" in shot and "film" not in shot:
        return shot
    if "film" not in shot and (default is None or default is False):
        return shot
    out = dict(shot)
    card = out.pop("film", {})
    if card is False:
        return out
    if default is None or default is False:
        default = {}
    if not isinstance(default, dict) or not isinstance(card, dict):
        raise ValueError("Flow film expects a JSON object or false")
    hints, sheet = direct({**default, **card})
    prompt = out.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("film requires a Flow prompt")
    out["prompt"] = prompt.rstrip() + " " + hints
    out["film_review"] = sheet
    return out
