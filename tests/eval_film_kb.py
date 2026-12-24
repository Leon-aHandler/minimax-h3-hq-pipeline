"""Measure local film retrieval against independently prepared question/evidence pairs.

Run --split dev during development. Keep --split holdout for a frozen version.
--check-only checks the selected labels against disk without importing film_kb.
No fixture metadata, category, answer text or source path enters the query.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import unicodedata
from urllib.parse import unquote

REPO = Path(__file__).resolve().parents[1]
CASES = Path(__file__).with_name("film_kb_cases.json")
EXTRA = Path(__file__).with_name("film_kb_extra.json")
AUDIT = Path(__file__).with_name("film_kb_audit.json")
KB_ROOT = REPO.parent / "movies" / "projects" / "AI短剧知识库"
EXACT = "精确参数"


def normalize(text):
    return re.sub(r"[\s*\x60]+", "", unicodedata.normalize("NFKC", text).casefold())


def contains(text, term):
    """Do not match '4步' in '14步' or '0.35' in '0.357'."""
    token = normalize(term)
    start = r"(?<!\d)(?<!\d\.)" if token[0].isdigit() else ""
    end = r"(?!\d)(?!\.\d)" if token[-1].isdigit() else ""
    return re.search(start + re.escape(token) + end, text) is not None


def grounded(text, case):
    norm = normalize(text)
    return all(contains(norm, term) for term in case["evidence"])


def load_cases(split):
    cases = json.loads(CASES.read_text("utf-8"))
    if split in ("extra", "audit"):
        extra = json.loads((AUDIT if split == "audit" else EXTRA).read_text("utf-8"))
        if len(extra) != 20 or len({c["query"] for c in extra + cases}) != 120:
            raise ValueError("Expected 20 new distinct questions")
        return extra
    if len(cases) != 100 or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Expected exactly 100 distinct fixture IDs")
    if len({c["query"] for c in cases}) != len(cases):
        raise ValueError("Duplicate fixture query")
    if Counter(c["split"] for c in cases) != {"dev": 70, "holdout": 30}:
        raise ValueError("Invalid dev/holdout partition")
    return [c for c in cases if split == "all" or c["split"] == split]


def validate_sources(cases, root):
    """Verify positives directly. A line offset may change after a Markdown edit."""
    expected = {c["source"] for c in cases if not c.get("abstain")}
    sources = {}
    for p in [*root.rglob("*.md"), REPO / "knowledge/dialogue.json"]:
        if p.name not in expected:
            continue
        if p.name in sources:
            raise ValueError(f"Ambiguous source name: {p.name}")
        sources[p.name] = p.read_text("utf-8-sig").splitlines()
    if expected - sources.keys():
        raise ValueError(f"Fixture documents missing: {sorted(expected - sources.keys())}")
    moved = {}
    for case in cases:
        if case.get("abstain"):
            if case.get("evidence") or case.get("source"):
                raise ValueError(f"Invalid unanswerable label: {case['id']}")
            continue
        lines = sources[case["source"]]
        matches = [i for i, s in enumerate(lines, 1) if grounded(s, case)]
        if not matches:
            raise ValueError(f"Evidence no longer in {case['source']}: {case['id']}")
        if case["source_line"] not in matches:
            moved[case["id"]] = matches
    return {"sources": len(sources), "line_changes": moved}


def score_case(case, result, elapsed_ms):
    """A hit must have both the document name and all evidence in one card."""
    hits = result["hits"][:5]
    abstained = result["abstained"]
    if not isinstance(abstained, bool):
        raise ValueError("Expected a boolean abstained flag")
    answerable = not case.get("abstain", False)
    rank, source_rank = None, None
    confusing = []
    records = []
    for i, hit in enumerate(hits, 1):
        source, text = unquote(hit["source"]), hit["text"]
        if answerable and case["source"].casefold() in source.casefold():
            source_rank = source_rank or i
            if grounded(text, case):
                rank = rank or i
        if i == 1 and answerable and rank != 1:
            confusing = [t for t in case.get("distractors", []) if contains(normalize(text), t)]
        records.append({k: hit.get(k) for k in ("id", "source", "line", "score", "level", "status")})
    # A refusal cannot earn answerable credit, even if debug hits are returned.
    rank = None if abstained else rank
    result_ok = rank is not None if answerable else abstained
    return dict(
        id=case["id"],
        query=case["query"],
        category=case["category"],
        answerable=answerable,
        ok=result_ok,
        abstained=abstained,
        rank=rank,
        source_rank=source_rank,
        first_hit_distractors=confusing,
        elapsed_ms=round(elapsed_ms, 3),
        hits=records,
    )


def ratio(n, count):
    return {"n": n, "total": count, "rate": round(n / count, 4) if count else None}


def retrieval_metrics(rows):
    """Denominator is always answerable questions, including false refusals."""
    size = len(rows)
    ranks = [r["rank"] for r in rows if r["rank"] is not None]
    return {
        **{f"hit@{k}": ratio(sum(rank <= k for rank in ranks), size) for k in (1, 3, 5)},
        "mrr@5": round(sum(1 / r for r in ranks) / size, 4) if size else None,
        "source@5": ratio(sum(bool(r["source_rank"]) and not r["abstained"] for r in rows), size),
        "false_refusals": ratio(sum(r["abstained"] for r in rows), size),
    }


def summarize(rows):
    positives = [r for r in rows if r["answerable"]]
    negatives = [r for r in rows if not r["answerable"]]
    exact = [r for r in positives if r["category"] == EXACT]
    times = sorted(r["elapsed_ms"] for r in rows)
    return {
        "questions": len(rows),
        "answerable": retrieval_metrics(positives),
        "exact_parameters": retrieval_metrics(exact),
        "unanswerable_refusals": ratio(sum(r["abstained"] for r in negatives), len(negatives)),
        "distractor_at_1": [r["id"] for r in rows if r["first_hit_distractors"]],
        "latency_ms": {
            "first": rows[0]["elapsed_ms"],
            "max": times[-1],
            "p50": times[math.ceil(0.50 * len(times)) - 1],
            "p95": times[math.ceil(0.95 * len(times)) - 1],
            "mean": round(sum(times) / len(times), 3),
        },
        "failed": [r["id"] for r in rows if not r["ok"]],
    }


def run(kb, cases):
    rows = []
    for case in cases:
        t = time.perf_counter()
        result = kb.search(case["query"], limit=5, engine="any", stage="any", purpose="research")
        elapsed = 1000 * (time.perf_counter() - t)
        rows.append(score_case(case, result, elapsed))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "all", "extra", "audit"), default="dev")
    parser.add_argument("--out", type=Path, help="New report (.json), e.g. runtime/film-kb/dev-01.json")
    parser.add_argument("--check-only", action="store_true", help="Check labels without running retrieval")
    parser.add_argument("--kb-root", type=Path, default=KB_ROOT, help="Source verification directory")
    args = parser.parse_args()
    if args.out and (args.out.exists() or args.out.suffix.lower() != ".json"):
        parser.error("--out must be a new JSON file")
    cases = load_cases(args.split)
    report = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": args.split,
        "fixture_sha256": hashlib.sha256(
            ({"extra": EXTRA, "audit": AUDIT}.get(args.split, CASES)).read_bytes()
        ).hexdigest(),
        "labels": validate_sources(cases, args.kb_root),
        "counts": dict(Counter(c["category"] for c in cases)),
    }
    if not args.check_only:
        t = time.perf_counter()
        sys.path.insert(0, str(REPO / "scripts"))
        from film_kb import KnowledgeBase

        kb = KnowledgeBase(library=args.kb_root, auto_refresh=False, mode="hybrid")
        report["index"] = kb.refresh()
        with kb.connect() as db:
            report["manifest"] = dict(db.execute("SELECT source,sha FROM documents ORDER BY source"))
            report["index_versions"] = dict(db.execute("SELECT k,v FROM meta"))
        report["code"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted((REPO / "scripts/film_kb").glob("*.py"))
        }
        report["init_ms"] = round(1000 * (time.perf_counter() - t), 3)
        rows = run(kb, cases)
        report["metrics"] = summarize(rows)
        report["by_category"] = {
            category: retrieval_metrics([r for r in rows if r["category"] == category])
            for category in sorted({r["category"] for r in rows if r["answerable"]})
        }
        report["results"] = rows
    compact = {
        k: v
        for k, v in report.items()
        if k not in ("results", "by_category", "manifest", "code", "index_versions")
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    for row in report.get("results", []):
        if not row["ok"]:
            print(row["id"], "拒答" if row["abstained"] else "未通过", row["query"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as sink:
            json.dump(report, sink, ensure_ascii=False, indent=2)
            sink.write("\n")


if __name__ == "__main__":
    main()
