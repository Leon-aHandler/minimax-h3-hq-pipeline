"""Build a new, offline lesson run. No model launch, reservation or upload."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from film_lesson import export_lesson
from film_school import LIBRARY
from lint_h3_cinema import lint_h3_project
from post_edit import _merge_pro_post_config


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def cli(name, *args):
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(HERE / name), *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", cwd=HERE.parent)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    return result.stdout


def check(project, out):
    if out.exists():
        raise FileExistsError(f"Select a new run directory to preserve previous reviews: {out}")
    source = read(project)
    root = export_lesson(source, out)
    review = read(root / "review.json")
    h3 = review["h3"]
    run = root / "flow"
    cli("flow_omni.py", "prepare", "--workflow", root / "flow.json", "--run", run, "--refs", root)
    cli("flow_omni.py", "board", "--run", run)
    jobs = read(run / "plan.json")["jobs"]
    # Keep the unedited native timeline. Inspect a sibling with the shared vertical preset.
    timeline = read(run / "timeline.json")
    timeline["post"] = _merge_pro_post_config(timeline, profile="pro", aspect_ratio=review["aspect_ratio"])
    write(run / "timeline-pro.json", timeline)
    profile = "kishotenketsu_drama"
    flow_report = json.loads(cli("flow_omni.py", "lint", "--run", run, "--profile", profile,
                                 "--timeline", run / "timeline-pro.json"))
    write(run / "lint.json", flow_report)
    h3_shots = []
    if list(jobs) != [row["id"] for row in review["shots"]] or timeline["total_frames"] != review["total_frames"]:
        raise ValueError("Shot order or duration changed")
    for row in review["shots"]:
        sid = row["id"]
        path = root / row["h3_prompt"]
        data = json.loads(cli("run_two_pass.py", "--dry-run", "--prompt-file", path, "--frames", h3["frames"],
                              "--pass1-width", h3["pass1"][0], "--pass1-height", h3["pass1"][1],
                              "--width", h3["pass2"][0], "--height", h3["pass2"][1]))
        plan = data["preflight"]
        write(root / "h3" / f"{sid}.preflight.json", data)
        for field in ("film_review", "performance_review"):
            if not (row.get(field) == plan.get(field) == jobs[sid].get(field)):
                raise ValueError(f"{sid} mismatched {field}")
        if not data["dry_run"] or plan["warnings"] or jobs[sid]["edits"][0]["frames"] != row["edit_frames"]:
            raise ValueError(f"{sid} check preflight or edit duration")
        h3_shots.append(dict(id=sid, prompt=path.read_text(encoding="utf-8"), frames=h3["frames"]))
    h3_report = lint_h3_project({"shots": h3_shots}, look_bible=source.get("look_bible"), profile=profile)
    write(root / "h3/lint.json", h3_report)
    if not (h3_report["passed"] and flow_report["passed"]):
        raise ValueError("Check both lint reports")
    result = dict(title=review["name"], stage="offline_preflight_only", shots=len(jobs),
                  frames=timeline["total_frames"], fps=review["fps"], matched_reviews=True,
                  h3_issues=[item["code"] for item in h3_report["issues"]],
                  flow_pro_issues=[item["code"] for item in flow_report["issues"]],
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (LIBRARY, project)})
    write(root / "validation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    opts = parser.parse_args()
    print(json.dumps(check(opts.project, opts.out_dir), ensure_ascii=False, indent=2))
