"""Choose V2 cards before writing either engine's shot files. No generative model required."""
from __future__ import annotations

from copy import deepcopy
import re

import kb_workflow
import knowledge_creation
from film_kb.ingest import FIELDS as STAGES
from film_school import FIELDS, library


def needs_draft(project):
    """A complete authored lesson is already a locked storyboard."""
    if "moments" in project or "structure" not in project or "story" not in project:
        return True
    if not isinstance(project.get("shots"), list):
        raise ValueError("Supply a shots array or a moments object")
    for i, shot in enumerate(project["shots"]):
        if isinstance(shot, dict):
            film = shot.get("film", {})
            if isinstance(film, dict) and (not {"beat", "camera", "staging"} <= film.keys()
                                           or (i == 0 and "opening" not in film)):
                return True
    return False


class Selection:
    """Retrieve only relevant card IDs. Never copy the text of a search hit into a prompt."""

    def __init__(self):
        self.kb = kb_workflow._database()
        self.book = library()
        self.report = {"local_only": True, "evidence": []}
        self.cache = {}

    def choose(self, field, context, keys, shot="project"):
        section = FIELDS[field]
        cards = self.book[section]
        allowed = [key for key in keys if key in cards]
        named = [key for key in allowed if cards[key]["label"] in context]
        allowed = named or allowed
        if not allowed:
            raise ValueError(f"{shot}: no compatible V2 {field}. Check the brief and shot count.")
        # Constrain ranking to physically compatible options. A failed/retired card
        # is not a fallback, even when there is only one possible match.
        refs = {section + "." + key: key for key in allowed}
        # Use semantic retrieval for open-ended questions. Do not grow the
        # query with the size of the library as new openings are added.
        query = context[:220]
        if len(refs) <= 8:
            query += " " + " ".join(refs)
        cache_key = tuple(refs) if len(refs) == 1 else (query, tuple(refs))
        if cache_key not in self.cache:
            result = self.kb.search(query, stage=STAGES[field], purpose="create", min_level=2, limit=20)
            snapshot = result["snapshot"]
            if self.report.setdefault("snapshot", snapshot) != snapshot:
                raise ValueError("Knowledge changed during draft. Please retry.")
            self.report["mode"] = result["mode"]
            hits = [] if result["abstained"] else result["hits"]
            hit = next((h for h in hits if h.get("version") == "2" and h.get("stage") == STAGES[field]
                        and knowledge_creation.direction(h, list(refs))), None)
            if not hit:
                raise ValueError(f"{shot}: no active V2 {field} match. Specify the card or check the index.")
            self.cache[cache_key] = {k: hit[k] for k in ("ref", "id", "source", "revision", "line", "level")}
        record = self.cache[cache_key]
        self.report["evidence"].append(dict(record, shot=shot))
        return refs[record["ref"]]


def _options(shot, scene):
    """Avoid adding partners, moving cameras or cutaways to spoken lines."""
    speech = "speech" in shot
    detail = re.search(r"细节|手指|手部|指尖|手掌|手里|insert shot|hands? only|only hands?|fingertip", scene, re.I)
    two = re.search(r"双人|两人|二人|two.shot|both people|the pair", scene, re.I)
    targets = knowledge_creation.targets({"prompt": scene}, "flow")
    camera = ["insert"] if detail and not speech else ["medium"]
    staging = ["prop"] if detail else ["listen"] if speech else ["depth"]
    if two and not detail:
        staging += ["together", "opposed", "sharedlook"]
        if re.search(r"桌|台面|柜台|桌案|counter|table|desk", scene, re.I):
            camera += ["pair"]
    if "directing" in targets and not two:
        staging = [ref.split(".")[1] for ref in targets["directing"]]
    if "camera" in targets:
        camera = [ref.split(".")[1] for ref in targets["camera"]]
    if not speech and re.search(r"反应近景|听者|listener|silent reaction", scene, re.I):
        camera, staging = ["reaction"], ["listen"]
    if not detail and re.search(r"全景|wide shot", scene, re.I):
        camera = ["wide"]
    return camera, staging


def _ordered(project, picker):
    """Arrange unordered story moments by a retrieved structure, or preserve an existing cut."""
    moments = {}
    if "moments" in project:
        raw = project.pop("moments")
        if not isinstance(raw, dict) or "shots" in project:
            raise ValueError("Provide one moments object or a shots array")
        aliases = {"goal": "want", "obstacle": "block", "decision": "choose", "cost": "price"}
        for name, moment in raw.items():
            key = aliases.get(name, name)
            if key in moments:
                raise ValueError(f"Duplicate moment for {key}")
            moments[key] = {"action": moment} if isinstance(moment, str) else moment
        project["shots"] = list(moments.values())
        project.setdefault("brief", project["name"])
    shots = project.get("shots")
    if not isinstance(shots, list) or not shots or not all(
        isinstance(s, dict) and isinstance(s.get("film", {}), dict) for s in shots
    ):
        raise ValueError("Provide the visible actions in moments or shots")
    structures = picker.book["structures"]
    options = []
    for name, card in structures.items():
        beats = card["beats"]
        if len(shots) != len(beats):
            continue
        if moments and set(beats) != moments.keys():
            continue
        if not moments and any(s.get("film", {}).get("beat", beat) != beat for s, beat in zip(shots, beats)):
            continue
        options.append(name)
    if "structure" not in project:
        context = [project.get("brief", ""), project["name"]]
        context.extend(str(s.get("action") or s.get("film", {}).get("action", "")) for s in shots)
        project["structure"] = picker.choose("structure", " ".join(context), options)
    if project["structure"] not in options:
        raise ValueError("The selected structure conflicts with the supplied moments or beats")
    beats = structures[project["structure"]]["beats"]
    if moments:
        project["shots"] = [moments[beat] for beat in beats]
    return beats


def draft(source, *, picker=None):
    """Resolve missing direction while preserving explicit shot order, action and dialogue."""
    project = deepcopy(source)
    if not isinstance(project.get("brief", ""), str) or not isinstance(project.get("setting"), str):
        raise ValueError("Provide a setting and optional text brief")
    if picker is None:
        picker = Selection()
    beats = _ordered(project, picker)
    project.setdefault("ambience", "Natural location ambience.")
    actions = {}
    for i, (beat, shot) in enumerate(zip(beats, project["shots"])):
        sid = shot.setdefault("id", f"S{i + 1:02d}")
        card = shot.setdefault("film", {})
        if "action" in shot:
            action = shot.pop("action")
            if card.setdefault("action", action) != action:
                raise ValueError(f"Conflicting actions for {sid}")
        action = card.get("action", shot.get("framing"))
        if not isinstance(action, str) or not action.strip():
            raise ValueError(f"Provide a visible action for {sid}")
        actions[beat] = action
        if "beat" not in card:
            card["beat"] = picker.choose("beat", action, [beat], sid)
        frame = shot.setdefault("framing", "Keep the established screen direction.")
        scene = f"{frame} {action} {project['setting']}"
        if i == 0 and "opening" not in card:
            choices = [k for k in picker.book["openings"] if k != "oddline" or "speech" in shot]
            question = f"开场 {project.get('brief', '')} {action}"
            if not any(picker.book["openings"][k]["label"] in question for k in choices):
                if knowledge_creation.targets({"prompt": "开场 " + action}, "flow").get("opening"):
                    choices = ["friction"]
            card["opening"] = picker.choose("opening", question, choices, sid)
        if knowledge_creation.restricted_visual(scene) and not {"camera", "staging"} <= card.keys():
            raise ValueError(f"{sid}: explicit visual exclusions require compatible film.camera and film.staging")
        camera, staging = _options(shot, scene)
        for field, choices in (("camera", camera), ("staging", staging)):
            if field not in card:
                card[field] = picker.choose(field, scene, choices, sid)
        shot.setdefault("title", picker.book["beats"][beat]["label"])
        shot.setdefault("sound", "Keep the ambience continuous.")
        shot.setdefault("check", picker.book["beats"][beat]["check"])
    # A local, editable story outline derives only from the creator's supplied actions.
    story = project.setdefault("story", {})
    if not isinstance(story, dict):
        raise ValueError("Provide a story object")
    for field, primary, index in (("goal", "want", 0), ("obstacle", "block", 1),
                                  ("cost", "price", -2), ("payoff", "payoff", -1)):
        story.setdefault(field, actions.get(primary, actions[beats[index]]))
    story.setdefault("next_question", "最后一个动作给下一场留下什么问题？")
    if picker.book != library():
        raise ValueError("V2 catalog changed during draft. Please retry.")
    return project, picker.report
