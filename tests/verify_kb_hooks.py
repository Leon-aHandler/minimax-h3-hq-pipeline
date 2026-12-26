"""Exercise both prompt compilers and the two post preflights on the real offline corpus.

python -B -X utf8 tests/verify_kb_hooks.py --out runtime/film-kb/hooks-NEW.json
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))

FILM = dict(
    structure="choice",
    beat="want",
    opening="friction",
    staging="opposed",
    camera="pair",
    benchmark="family",
    action="A hand stops the other hand.",
)
DIMS = ((960, 544), (1440, 832), 124, (1, 2))
EXPECTED = {
    "story": {"structures.choice", "beats.want"},
    "opening": {"openings.friction"},
    "directing": {"staging.opposed"},
    "camera": {"camera.pair"},
    "market": {"benchmarks.family"},
    "acting": {"profiles.natural"},
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(relative):
    return (ROOT / relative).read_text(encoding="utf-8-sig").strip()


def payload(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")


def validate_sheet(kb, sheet, engine, *, post=False):
    require(sheet["local_only"] and sheet["engine"] == engine, "Review routing mismatch")
    stages = {"post"} if post else {*EXPECTED, "production"}
    require({row["stage"] for row in sheet["items"]} == stages, f"{engine}: unexpected stages")
    for row in sheet["items"]:
        stage = row["stage"]
        require(row["mode"] == "hybrid", f"{engine} {stage}: offline hybrid models unavailable")
        require(not row["abstained"] and row["evidence"], f"{engine} {stage}: no evidence")
        found, routes = set(), set()
        for ref in row["evidence"]:
            card = kb.get(ref["id"])
            require(card and card["revision"] == ref["revision"], f"Stale evidence: {ref['id']}")
            for field in ("source", "line", "level", "status"):
                require(card[field] == ref[field], f"Incorrect {field}: {ref['id']}")
            require(
                card["status"] in ("active", "draft") and card["level"] >= "K1",
                f"Unexpected status or level: {ref['id']}",
            )
            require(
                card["stage"] == stage and card["engine"] in ("any", engine),
                f"{engine} {stage}: incompatible evidence {ref['id']}",
            )
            routes.add(card["engine"])
            if ref.get("ref") in EXPECTED.get(stage, set()):
                book = "dialogue.json" if stage == "acting" else "film_v2.json"
                require(
                    card["source"] == "knowledge/" + book and card["ref"] == ref["ref"],
                    f"Wrong source for {ref['ref']}",
                )
                found.add(ref["ref"])
        missing = EXPECTED.get(stage, set()) - found
        require(not missing, f"{engine} {stage}: missing direct matches {missing}")
        if stage == "production":
            require(engine in routes, f"No engine-specific check for {engine}")


def verify_creation(kb, work):
    """Check real default prompts against explicit legacy requests and replay the saved plan."""
    from dialogue_direction import HEADERS
    from film_lesson import compile_lesson
    import flow_omni as flow
    from h3_preflight import preflight
    from run_two_pass import build_graph
    from knowledge_creation import spoken

    cases = [
        ("handoff", "店员用右手把钥匙递给客人。", ["明天再来。"], {"staging.prop", "profiles.natural"}),
        ("detail", "手部特写，指尖按下按钮。", [], {"camera.insert", "staging.prop"}),
        ("reply", "两个人在门边交谈。", ["你来吗？", "我留下。"], {"rules.response"}),
        ("conflict", "固定机位同时要求镜头推近。", [], set()),
    ]
    wf = dict(name="知识应用验收", width=720, aspect_ratio="16:9", total_frames=len(cases) * 120, shots=[])
    for key, scene, lines, _ in cases:
        wf["shots"].append(dict(id=key, seconds=6, has_dialogue=bool(lines),
                                prompt=scene + " ".join(f"“{line}”" for line in lines),
                                edits=[dict(frames=120, **{"in": 0, "out": 5})]))
    old = flow.compile_plan(wf, ROOT, no_knowledge=True)
    jobs = flow.compile_plan(wf, ROOT)
    root = work / "default"
    flow.prepare(root, wf, jobs)
    replay = flow.compile_plan(wf, ROOT, previous_plan=flow.read(root / "plan.json"))
    require(replay == jobs, "Saved Flow plan not preserved")
    rows = []
    for key, scene, lines, expected in cases:
        text = HEADERS[0] + " " + scene + " ".join(
            f"(S{i}) <d>[Chinese] {line}</d>" for i, line in enumerate(lines, 1)
        ) + "\n\n" + HEADERS[1] + " Room tone.\n\n" + HEADERS[2] + " None."
        graph = build_graph(*DIMS, text)
        disabled = build_graph(*DIMS, "@knowledge false\n" + text)
        require("knowledge_review" not in preflight(disabled), "Disabled H3 loaded the index")
        h3_sheet = preflight(graph)["knowledge_review"]
        after = graph["5"]["inputs"]["prompt"]
        require(after.partition(HEADERS[1])[2] == text.partition(HEADERS[1])[2], "H3 sound changed")
        require(preflight(graph)["knowledge_review"] == h3_sheet, "Repeated H3 preflight changed")
        restored = json.loads(payload(graph))
        restored["5"]["inputs"]["prompt"] = text
        require(restored == json.loads(payload(disabled)), "H3 changed more than the prompt")
        job = jobs[key]
        require((job["fingerprint"] != old[key]["fingerprint"]) == bool(expected), "Wrong Flow identity")
        require((root / "prompts" / (key + ".txt")).read_text("utf-8").strip() == job["prompt"],
                "Saved prompt differs from plan")
        for engine, before, final, sheet in (
            ("h3", text, after, h3_sheet),
            ("flow", old[key]["prompt"], job["prompt"], job["knowledge_review"]),
        ):
            changes = sheet["applied"]
            require(all(i["mode"] == "hybrid" for i in sheet["items"]), "Expected hybrid search")
            require(expected <= {a["ref"] for a in changes}, f"{engine} {key}: missing {expected}")
            require(spoken(final, engine) == lines, f"{engine} {key}: dialogue changed")
            require(bool(changes) == bool(expected) == (before != final), f"{engine} {key}: wrong application")
            for a in changes:
                card = kb.get(a["id"])
                require(card["status"] == "active" and card["revision"] == a["revision"]
                        and card["source"] == a["source"] and card["level"] >= "K2"
                        and final.count(a["direction"]) == 1, f"{engine} {key}: ungrounded change")
            codes = [c["code"] for c in sheet["checks"]]
            if not expected:
                require("KB_CAMERA_CONFLICT" in codes, "Contradictory camera request missed")
            rows.append(dict(engine=engine, shot=key, before=before, after=final, applied=changes, checks=codes))

    files = compile_lesson(json.loads(read("examples/knowledge-brief.json")))
    review = json.loads(files["review.json"])
    selected = review["draft"]["evidence"]
    require(review["draft"]["mode"] == "hybrid" and review["structure"] == "choice", "Brief ranking failed")
    require(all(kb.get(i["id"])["revision"] == i["revision"] for i in selected), "Stale draft evidence")
    story_jobs = flow.compile_plan(json.loads(files["flow.json"]), ROOT)
    for row in review["shots"]:
        shot = story_jobs[row["id"]]
        graph = build_graph((576, 1024), (864, 1536), 124, (1, 2), files[row["h3_prompt"]])
        plan = preflight(graph)
        require(row["film_review"] == plan["film_review"] == shot["film_review"], "Brief lost direction")
        require(spoken(graph["5"]["inputs"]["prompt"], "h3") == spoken(shot["prompt"], "flow"),
                "Brief dialogue did not survive both compilers")
    return dict(comparisons=rows, replay_equal=True, drafted_shots=len(story_jobs), draft_selections=selected)


def verify(work):
    from dialogue_direction import FLOW_LINE, H3_LINE
    from film_kb import KnowledgeBase
    import flow_omni as flow
    from h3_preflight import preflight
    import post_delivery
    from run_two_pass import build_graph

    # A fresh, isolated index uses the current source files and actual CPU models.
    # No feedback is written or copied from the operator's persistent database.
    kb = KnowledgeBase(auto_refresh=False)
    stats = kb.stats()
    require(stats["mode"] == "hybrid" and stats["vectors"] > 0, "Real offline vectors required")
    raw = read("examples/dialogue-h3.txt")
    marked = "@film " + json.dumps(FILM) + "\n" + raw
    before = build_graph(*DIMS, "@knowledge false\n" + marked)
    graph = build_graph(*DIMS, '@knowledge {"hooks":false}\n' + marked)
    base_plan, plan = preflight(before), preflight(graph)
    require("knowledge_review" not in base_plan, "Unexpected H3 review when disabled")
    require(payload(before) == payload(graph), "H3 serialized graph changed")
    require(plan["film_review"] == base_plan["film_review"], "H3 direction changed")
    require(plan["performance_review"] == base_plan["performance_review"], "H3 performance changed")
    rainy = build_graph(*DIMS, read("prompts/rainy-car-dialogue-v1.txt"))
    checked = build_graph(*DIMS, read("examples/kb-h3.txt"))
    require(payload(rainy) == payload(checked), "Rainy baseline graph changed")

    wf = dict(json.loads(read("examples/dialogue-flow.json")), film=FILM)
    old = flow.compile_plan(dict(wf, knowledge=False), ROOT)["desk"]
    enabled = dict(wf, hooks=False)
    jobs = flow.compile_plan(enabled, ROOT)
    job = jobs["desk"]
    require("knowledge_review" not in old, "Unexpected Flow review when disabled")
    for key in ("prompt", "fingerprint", "film_review", "performance_review"):
        require(old[key] == job[key], f"Flow {key} changed")
    require(job["film_review"] == plan["film_review"], "Film cards differ across engines")
    expected_lines = H3_LINE.findall(raw)
    require(
        expected_lines and H3_LINE.findall(graph["5"]["inputs"]["prompt"]) == expected_lines,
        "H3 dialogue changed",
    )
    require(
        [a or b for a, b in FLOW_LINE.findall(job["prompt"])] == expected_lines,
        "Flow dialogue differs from H3 source",
    )
    local = work / "flow"
    flow.prepare(local, enabled, jobs)
    require((local / "prompts/desk.txt").read_text("utf-8").strip() == old["prompt"], "Flow file changed")
    require(flow.read(local / "plan.json")["jobs"]["desk"] == job, "Local plan lost review data")

    sheets = [plan["knowledge_review"], job["knowledge_review"]]
    for engine, sheet in zip(("h3", "flow"), sheets):
        validate_sheet(kb, sheet, engine)
    for version in (1, 2):
        out = work / f"post-v{version}"
        with redirect_stdout(StringIO()) as log:
            ok = post_delivery.deliver(ROOT / "examples/kb-post.json", out, check=True, v2=version == 2)
        require(ok and not out.exists(), f"V{version} check failed or wrote delivery files")
        item, _ = json.JSONDecoder().raw_decode(log.getvalue().lstrip())
        validate_sheet(kb, item["knowledge_review"], "h3", post=True)
        sheets.append(item["knowledge_review"])
    return dict(
        ok=True,
        creation=verify_creation(kb, work),
        stats=stats,
        graph_equal=True,
        rainy_graph_equal=True,
        prompts_equal=True,
        fingerprints_equal=True,
        dialogue_equal=True,
        dialogue=expected_lines,
        graph_sha256=hashlib.sha256(payload(graph)).hexdigest(),
        flow_fingerprint=job["fingerprint"],
        post_checks=["V1", "V2"],
        delivery_written=False,
        expected_refs=sorted(set().union(*EXPECTED.values())),
        sheets=sheets,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="New JSON file (never overwritten)")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output path. Existing results are preserved.")
    start = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    with TemporaryDirectory(prefix="verify-film-kb-") as tmp:
        work = Path(tmp)
        os.environ["FILM_KB_HOME"] = str(work / "index")
        result = verify(work)
    result.update(
        elapsed_s=round(time.perf_counter() - start, 3),
        checked_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(f"PASS H3, Flow, post V1/V2. {len(result['expected_refs'])} shared references, "
          f"{len(result['creation']['comparisons'])} prompt comparisons, "
          f"{result['creation']['drafted_shots']} storyboard shots. {args.out}")


if __name__ == "__main__":
    main()
