"""Export one shot per story beat for offline H3 and Google Flow preparation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dialogue_direction import FLOW_LINE, H3_LINE, HEADERS, flow_shot, h3_prompt
from film_brief import Selection, draft, needs_draft
import drama_hooks
import kb_workflow
from film_school import flow_direction, h3_direction, library


FPS, H3_FRAMES, FLOW_SECONDS = 24, 124, 6
MAX_EDIT_FRAMES = FPS * 5


def _text(obj, name):
    value = obj.get(name) if isinstance(obj, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing text for {name}")
    if (re.search(r'[<>"“”\x00-\x1f]|@(film|performance|knowledge)\b', value, re.I)
            or any(tag in value for tag in HEADERS)):
        raise ValueError(f"Use a single line without quotes or model tags for {name}")
    return value.strip()


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _shot(project, shot, sid):
    frames = shot.get("edit_frames", MAX_EDIT_FRAMES)
    if type(frames) is not int or not 1 <= frames <= MAX_EDIT_FRAMES:
        raise ValueError(f"{sid} edit_frames must be an integer in 1..{MAX_EDIT_FRAMES}")
    if "speech" in shot and frames != MAX_EDIT_FRAMES:
        raise ValueError(f"{sid} dialogue requires {MAX_EDIT_FRAMES} frames for the full cue")
    card = {"structure": project["structure"], **shot["film"]}
    scene = f"{_text(project, 'setting')} {_text(shot, 'framing')}"
    sound = f"{_text(project, 'ambience')} {_text(shot, 'sound')}"
    directives = ["@film " + json.dumps(card, ensure_ascii=False)]
    edit = {"in": 0, "out": frames / FPS, "frames": frames}
    flow = {
        "id": sid, "title": _text(shot, "title"), "film": card, "seconds": FLOW_SECONDS,
        "has_dialogue": "speech" in shot, "edits": [edit], "check": _text(shot, "check"),
    }
    expected = []
    h3_line = flow_line = ""
    if "speech" in shot:
        speech = shot["speech"]
        line = _text(speech, "line")
        speaker = _text(speech, "speaker")
        voice = _text(project.get("voices"), speaker)
        turn = {"speaker": speaker, "voice": voice, "aim": _text(speech, "aim"),
                "stress": _text(speech, "stress")}
        flow["performance"] = {"profile": "natural", "turns": [turn]}
        directives.append("@performance " + json.dumps(flow["performance"], ensure_ascii=False))
        expected = [line]
        cue = f"{speaker} speaks in Mandarin before the fifth second"
        h3_line = f" (S1) {cue} <d>[Chinese] {line}</d>"
        flow_line = f" {cue} “{line}”"
        sound += (" One clear foreground voice. No other voices." if "brief" in project
                  else " One clear foreground voice. The listener stays silent.")
        edit["subs"] = [[0.5, 4.5, line]]
    else:
        scene += f" Complete the action within {frames / FPS:g} seconds and hold the result."
        sound += (" No speech. Keep any visible mouths closed." if "brief" in project
                  else " No speech. Both mouths stay closed.")

    flow["prompt"] = scene + flow_line + " " + sound
    h3 = "\n".join(directives) + (
        f"\nintegrated_multimodal_description: [Shot 1] {scene}{h3_line}"
        f"\n\noverall_soundscape: {sound}\n\nnon_diegetic_music: None.\n"
    )

    # Compare the two native compilers in memory. Export only their unexpanded inputs.
    directed, sheet = h3_direction(h3)
    h3_text, performance = h3_prompt(directed)
    compiled = flow_shot(flow_direction(flow))
    if not sheet or sheet != compiled.get("film_review") or performance != compiled.get("performance_review"):
        raise ValueError(f"{sid} H3 and Flow review sheets differ")
    flow_lines = [a or b for a, b in FLOW_LINE.findall(compiled["prompt"])]
    if H3_LINE.findall(h3_text) != expected or flow_lines != expected:
        raise ValueError(f"{sid} spoken words changed during compilation")
    review = {
        "id": sid, "title": flow["title"], "h3_prompt": f"h3/{sid}.txt",
        "flow_shot": sid, "edit_frames": frames, "check": flow["check"], "film_review": sheet,
        "speech": shot.get("speech"), "selected_take": None, "notes": "",
    }
    if performance:
        review["performance_review"] = performance
    return h3, flow, review


def compile_lesson(project):
    """Compile authored shots directly, or resolve a partial brief against the local index first."""
    name = _text(project, "name")
    enabled = project.get("knowledge", True)
    if type(enabled) is not bool:
        raise ValueError("Lesson knowledge must be true or false")
    selection = picker = None
    if needs_draft(project):
        if not enabled:
            raise ValueError("Without knowledge supply a complete project with structure and film cards")
        picker = Selection()
        project, selection = draft(project, picker=picker)
    story = project.get("story")
    for field in ("goal", "obstacle", "cost", "payoff", "next_question"):
        _text(story, field)
    structure = _text(project, "structure")
    beats = library()["structures"].get(structure, {}).get("beats")
    shots = project.get("shots")
    if not beats or not isinstance(shots, list) or len(shots) != len(beats):
        raise ValueError(f"Supply one shot for each beat of a known structure, got {structure!r}")
    workflow = {
        "name": name, "model": "Omni 1.2 Flash", "references": ".", "aspect_ratio": "9:16",
        "width": 1080, "height": 1920, "fps": FPS,
        "style": "No background music or score. No on-screen text, subtitles or watermarks.",
        "shots": [],
    }
    if "look_bible" in project:
        workflow["look_bible"] = project["look_bible"]
    if not enabled:
        workflow["knowledge"] = False
    review = {
        "name": name, "story": story, "structure": project["structure"],
        "aspect_ratio": workflow["aspect_ratio"], "fps": FPS,
        "h3": {"frames": H3_FRAMES, "pass1": [576, 1024], "pass2": [864, 1536]},
        "flow": {"seconds": FLOW_SECONDS, "workflow": "flow.json"},
        "instructions": [
            "每镜从原片首帧取 edit_frames 帧。成片区间从 start_frame 起，到 stop_frame 前一帧止。",
            "字幕时间为占位，收片后对原声检查尾字、闭口和动作落点再调整。",
            "先静音看谁在改变局面，再盲听说话意图。连放检查人物位置、道具、光向和音色。",
            "记录选用的引擎、候选版本、问题时间点及修改建议。空白表示尚未审片。",
        ],
        "shots": [],
    }
    files = {}
    if selection:
        files["project.json"] = _json(project)
        review["draft"] = selection
    hook_config = project.get("hooks", True)
    hook_book = None
    if enabled and drama_hooks.options(hook_config) is not None:
        kb = picker.kb if picker else kb_workflow._database()
        hook_book = drama_hooks.Library(kb, selection["snapshot"] if selection else None)
        review["hook_arc"] = {
            "question": (_text(story, "hook_question") if "hook_question" in story else
                         f"开场的动作遇到阻力后，人物会怎样选择？目标是「{story['goal']}」"),
            "promise": "S01", "resolution": f"S{len(shots):02d}", "payoff": story["payoff"],
            "next_question": story["next_question"], "timeline": [], "local_only": True,
        }
    last_accent = -10.
    cursor = 0
    for i, (shot, beat) in enumerate(zip(shots, beats)):
        sid = f"S{i + 1:02d}"
        if not isinstance(shot, dict) or shot.get("id") != sid:
            raise ValueError(f"Expected sequential shot ID {sid}")
        card = shot.get("film")
        if not isinstance(card, dict) or card.get("beat") != beat or "structure" in card:
            raise ValueError(f"{sid} must use beat {beat} and inherit the project structure")
        if (i == 0) != ("opening" in card):
            raise ValueError("Set opening on S01 only")
        h3, flow, row = _shot(project, shot, sid)
        if not enabled:
            h3 = "@knowledge false\n" + h3
        else:
            opts = drama_hooks.options(shot.get("hooks", hook_config)) if hook_book else None
            if opts:
                role = "opening" if i == 0 else "ending" if i == len(shots)-1 else "middle"
                if opts["role"] == "auto":
                    # Leave breathing space between adjacent setups; never suppress the payoff.
                    opts["role"] = "bridge" if role == "middle" and cursor/FPS-last_accent < 6 else role
                opts["seconds"] = min(row["edit_frames"]/FPS, opts.get("seconds", FLOW_SECONDS))
                material = dict(flow, film_review=row["film_review"], performance_review=row.get("performance_review"))
                plan = drama_hooks.design(hook_book, material, "flow", opts)
                row["hooks"] = plan
                for cue in plan["cues"]:
                    review["hook_arc"]["timeline"].append(dict(
                        cue, shot=sid, start_frame=cursor+round(cue["start"]*FPS),
                        end_frame=cursor+round(cue["end"]*FPS)))
                if plan["cues"]:
                    last_accent = cursor/FPS
            flow["hooks"] = opts or False
            h3 = "@knowledge " + json.dumps({"hooks": flow["hooks"]}) + "\n" + h3
        files[row["h3_prompt"]] = h3
        workflow["shots"].append(flow)
        row["start_frame"] = cursor
        cursor += row["edit_frames"]
        row["stop_frame"] = cursor
        review["shots"].append(row)
    workflow["total_frames"] = review["total_frames"] = cursor
    review["duration_seconds"] = cursor / FPS
    return {**files, "flow.json": _json(workflow), "review.json": _json(review)}


def export_lesson(project, out_dir: Path):
    files = compile_lesson(project)
    if ".." in out_dir.parts:
        raise ValueError("Choose an output directory without parent traversal")
    root = out_dir.resolve()
    pending = {}
    # Validate the entire batch before creating files. Reject redirected subdirectories.
    for relative, text in files.items():
        path = root / relative
        if path.resolve() != path or not path.is_relative_to(root) or path.is_symlink():
            raise ValueError(f"Unsafe output path: {relative}")
        data = text.encode("utf-8")
        if path.exists():
            if not path.is_file() or path.read_bytes() != data:
                raise FileExistsError(f"Existing output differs: {path}. Choose a new --out-dir.")
        else:
            pending[path] = data
    for path, data in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-knowledge", action="store_true", help="Replay a fully authored lesson offline without retrieval")
    args = parser.parse_args(argv)
    try:
        project = json.loads(args.project.read_text("utf-8-sig"))
        if args.no_knowledge:
            project["knowledge"] = False
        print(export_lesson(project, args.out_dir))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
