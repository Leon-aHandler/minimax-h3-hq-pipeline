"""Verify V2 retrieval, both native compilers and offline replay. Never submit generation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

QUESTIONS = (
    ("如何控制短剧钩子密度，避免每个镜头都在刺激观众？", "DH-TAXONOMY"),
    ("一句还没说完的台词怎样制造悬念？", "DH-UNFINISHED"),
    ("如何让脚步声由远及近，听出危险在靠近？", "DH-SPACE"),
    ("对白落下前怎样压低已有配乐？", "DH-MUSIC-DIP"),
    ("画外声如何先于画面出现？", "DH-LEAD"),
    ("首三秒如何让人看懂阻力？", "DH-FIRST3"),
    ("怎样避免开场台词提前剧透？", "DH-FAIL-SPOILER"),
    ("如何验证 Google Flow 实拍钩子的有效性？", "DH-VERIFY-FLOW"),
)


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def verify(root):
    import drama_hooks
    import film_lesson
    import flow_omni as flow
    import kb_workflow
    from dialogue_direction import HEADERS
    from h3_preflight import preflight
    from knowledge_creation import spoken
    from run_two_pass import build_graph

    kb = kb_workflow._database()
    library = drama_hooks.Library(kb)
    modules = {c["film"]["module"] for c in library.cards.values()}
    require(len(modules) == 8 and len(library.cards) >= 40, "Check the index and card feedback")
    exact = {}
    for key in sorted(library.cards):
        hit = kb.search(key, limit=1)["hits"][0]
        require(hit["id"] == key and hit["revision"] == library.cards[key]["revision"], key)
        exact[key] = hit["revision"]
    queries = []
    for q, expected in QUESTIONS:
        result = kb.search(q, limit=3)
        hits = [h["id"] for h in result["hits"]]
        queries.append(dict(query=q, expected=expected, hits=hits, rank=hits.index(expected)+1 if expected in hits else None))
    write(root / "retrieval.json", dict(index=kb.stats(), exact=exact, natural=queries))
    require(all(row["rank"] for row in queries), queries)

    brief = flow.read(ROOT / "examples/drama-hook-brief.json")
    base = film_lesson.export_lesson(brief, root / "lesson")
    review = flow.read(base / "review.json")
    wf = flow.read(base / "flow.json")
    jobs = flow.compile_plan(wf, base)
    raw = flow.compile_plan(wf, base, no_knowledge=True)
    folder = root / "flow"
    flow.prepare(folder, wf, jobs)
    flow.board(folder, jobs, "https://flow.google.com/")
    replay = flow.compile_plan(wf, base, previous_plan=flow.read(folder / "plan.json"))
    require(jobs == replay, "Flow resume changed a job")
    timeline = flow.read(folder / "timeline.json")
    require("direction" not in json.dumps(timeline), "Private direction in edit")
    (root / "h3").mkdir()
    dims = review["h3"]
    rows = []
    for index, shot in enumerate(review["shots"]):
        sid = shot["id"]
        source = (base / shot["h3_prompt"]).read_text("utf-8-sig").strip()
        graph = build_graph(dims["pass1"], dims["pass2"], dims["frames"], (1, 2), source)
        plan = preflight(graph)
        h3 = graph["5"]["inputs"]["prompt"]
        other = jobs[sid]["prompt"]
        cues = shot["hooks"]["cues"]
        require(cues == plan["knowledge_review"]["hooks"]["cues"]
                == jobs[sid]["knowledge_review"]["hooks"]["cues"], sid + " inconsistent cues")
        require(h3.partition(HEADERS[1])[2] == source.partition(HEADERS[1])[2], sid + " soundtrack")
        for engine, before, final in (("h3", source, h3), ("flow", raw[sid]["prompt"], other)):
            require(spoken(final, engine) == spoken(before, engine), sid + " dialogue")
            require(all(final.count(c["direction"]) == 1 for c in cues), sid + " missing direction")
            require("DH-" not in final and "knowledge/cards" not in final, sid + " private data")
        handoff = timeline["clips"][index]["hooks"]
        require(bool(cues) == bool(handoff), sid + " wrong handoff")
        if cues:
            require(jobs[sid]["fingerprint"] != raw[sid]["fingerprint"], sid + " stale fingerprint")
            require({c["ref"] for c in cues} <= {c["ref"] for c in handoff["cues"]}, sid + " missing cue")
        write(root / "h3" / (sid + ".json"), dict(dry_run=True, preflight=plan, final_prompt=h3))
        rows.append(dict(shot=sid, role=shot["hooks"]["role"], refs=[c["ref"] for c in cues],
                         spoken=spoken(h3, "h3"), cues=cues))
    require([r["shot"] for r in rows if r["refs"]] == ["S01", "S03", "S05"], "Hook density")
    require({c["channel"] for r in rows for c in r["cues"]} == {"story", "audio", "visual"}, "Channel")
    require(rows[3]["spoken"] == ["你去吧，今天我守店。"], "Missing original line")
    result = dict(dry_run=True, mode=kb.stats()["mode"], exact=len(exact), modules=sorted(modules),
                  ranks=[q["rank"] for q in queries], replay=True, shots=rows)
    write(root / "results.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    out = parser.parse_args().out_dir.resolve()
    out.mkdir(parents=True)
    os.environ.setdefault("FILM_KB_HOME", str(out / "index"))
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    verify(out)
