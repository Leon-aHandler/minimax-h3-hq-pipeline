"""Offline film library, manual reviews and production planning."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from film_kb import KnowledgeBase
from film_kb.ingest import STAGES, ENGINES, PURPOSES


def parse():
    parser = argparse.ArgumentParser(description="影视制作知识检索")
    parser.add_argument("--mode", choices=["hybrid", "lexical", "auto"], default="auto")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("stats", "issues"):
        commands.add_parser(name)
    commands.add_parser("index").add_argument("--rebuild", action="store_true")
    cmd = commands.add_parser("search")
    cmd.add_argument("query")
    cmd.add_argument("--engine", choices=ENGINES, default="any")
    cmd.add_argument("--stage", choices=STAGES, default="any")
    cmd.add_argument("--purpose", choices=PURPOSES, default="research")
    cmd.add_argument("--min-level", type=int, default=0)
    cmd.add_argument("--limit", type=int, default=5)
    cmd.add_argument("--json", action="store_true")
    cmd = commands.add_parser("plan", help="将一个制作需求拆成多阶段核对表")
    cmd.add_argument("query")
    cmd.add_argument("--engine", choices=ENGINES, default="any")
    cmd.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=["story", "opening", "directing", "camera", "acting", "production", "post"],
    )
    cmd = commands.add_parser("get")
    cmd.add_argument("id")
    cmd = commands.add_parser("history")
    cmd.add_argument("--limit", type=int, default=50)
    cmd.add_argument("--verdict", default="any")
    cmd = commands.add_parser("feedback")
    cmd.add_argument("id")
    cmd.add_argument("verdict", choices=["useful", "irrelevant", "saved", "liked", "failed"])
    cmd.add_argument("--query", default="")
    cmd.add_argument("--note", default="")
    cmd.add_argument("--revision")
    cmd = commands.add_parser("review")
    cmd.add_argument("id")
    cmd.add_argument("--revision", required=True)
    cmd.add_argument("--level", choices=[f"K{n}" for n in range(6)], required=True)
    cmd.add_argument("--record", required=True, help="实测记录或审核依据")
    cmd.add_argument("--approval", default="")
    cmd.add_argument("--projects", nargs="+")
    cmd.add_argument("--status", default="active")
    cmd = commands.add_parser("serve")
    cmd.add_argument("--port", type=int, default=8767)
    cmd.add_argument("--open", action="store_true")
    commands.add_parser("stop").add_argument("--port", type=int, default=8767)
    return vars(parser.parse_args())


def main():
    opts = parse()
    command = opts.pop("command")
    if command == "stop":
        from film_kb.web import running

        print("服务正在停止" if running(opts["port"], stop=True) else "未检测到本地检索服务")
        return
    kb = KnowledgeBase(mode=opts.pop("mode"))
    if command == "serve":
        from film_kb.web import serve

        kb.refresh()
        serve(kb, opts["port"], opts["open"])
        return
    if command == "search":
        as_json = opts.pop("json")
        result = kb.search(**opts)
        if not as_json:
            print(f"{result['mode']} · {result['elapsed_ms']} ms · {result['reason']}")
            for i, hit in enumerate(result["hits"], 1):
                print(f"\n{i}. {hit['title']}  [{hit['level']} · {hit['status']}]")
                print(hit["text"])
                print(f"{hit['source']} #{hit['line']}  {hit['id']}@{hit['revision']}")
            return
    elif command == "plan":
        from kb_workflow import Adviser, TOPICS

        adviser = Adviser()
        adviser.kb = kb
        result = []
        for stage in dict.fromkeys(opts["stages"]):
            value = dict(
                stage=stage,
                query=(TOPICS[stage] + " " + opts["query"])[:500],
                purpose="diagnose" if stage == "post" else "create",
                limit=3,
            )
            result.append(adviser.review(value, opts["engine"], {}))
    elif command == "index":
        result = kb.refresh(opts["rebuild"])
    else:
        action = {
            "get": kb.get,
            "issues": kb.problems,
            "history": kb.history,
            "stats": kb.stats,
            "feedback": kb.feedback,
            "review": kb.decide,
        }[command]
        result = action(**opts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as exc:
        sys.exit(str(exc))
