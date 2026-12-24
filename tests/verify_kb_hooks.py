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
    before = build_graph(*DIMS, marked)
    graph = build_graph(*DIMS, "@knowledge true\n" + marked)
    base_plan, plan = preflight(before), preflight(graph)
    require("knowledge_review" not in base_plan, "Unexpected H3 review when disabled")
    require(payload(before) == payload(graph), "H3 serialized graph changed")
    require(plan["film_review"] == base_plan["film_review"], "H3 direction changed")
    require(plan["performance_review"] == base_plan["performance_review"], "H3 performance changed")
    rainy = build_graph(*DIMS, read("prompts/rainy-car-dialogue-v1.txt"))
    checked = build_graph(*DIMS, read("examples/kb-h3.txt"))
    require(payload(rainy) == payload(checked), "Rainy baseline graph changed")

    wf = dict(json.loads(read("examples/dialogue-flow.json")), film=FILM)
    old = flow.compile_plan(wf, ROOT)["desk"]
    enabled = dict(wf, knowledge=True)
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
    print(f"PASS H3, Flow, post V1/V2. {len(result['expected_refs'])} shared references. {args.out}")


if __name__ == "__main__":
    main()
