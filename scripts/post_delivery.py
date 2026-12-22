"""Shared local post and delivery for H3, Google Flow and mixed short films."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import post_edit
import post_nle
import post_qa
from post_sources import prepare
from qa_media import file_hash


def deliver(timeline, out_dir, *, name="Film", check=False, test=False,
            strict=False, asr=False, baseline=None):
    timeline = timeline.resolve(strict=True)
    out_dir = out_dir.resolve()
    post_edit._validate_stem_name(name)
    edl = prepare(timeline)
    origins = [clip["origin"] for clip in edl["clips"]]
    sources = {item["path"]: item["sha256"] for origin in origins
               for item in (origin, origin.get("video_override")) if item}
    print("Sources:", ", ".join(f"{c['id']}={c['origin']['engine']}" for c in edl["clips"]))
    options = dict(name=name, profile="pro", prepared_edl=edl)
    if check or test:
        post_edit.conform(timeline, out_dir, check=check, test=test, **options)
        return True

    # Reserve one fresh directory per delivery. No existing film, report or draft is overwritten.
    post_edit.conform(timeline, out_dir, check=True, **options)
    out_dir.mkdir(parents=True, exist_ok=False)
    post_edit.conform(timeline, out_dir, **options)
    ir = out_dir / f"{name}.edit_ir.json"
    nle = out_dir / "NLE"
    result = post_nle.export_all(ir, nle, validate=True)
    (out_dir / "nle_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    qc = post_qa.run_delivery_qa(ir, out_dir / "QC", nle_dir=nle, baseline_path=baseline,
                                run_asr=asr, strict=strict)
    changed = [path for path, digest in sources.items() if file_hash(Path(path)) != digest]
    ok = bool(qc["ok"] and result["validation"]["ok"] and not changed)
    summary = dict(ok=ok, project_name=name, edit_ir=ir.name, qc="QC/qc_report.json",
                   nle="nle_validation.json", sources=sources, changed_sources=changed,
                   master_sha256=file_hash(out_dir / f"{name}.mp4"))
    (out_dir / "delivery.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in qc["warnings"]:
        print("WARN:", item)
    for item in qc["errors"] + result["validation"]["errors"] + changed:
        print("ERROR:", item, file=sys.stderr)
    print("Delivery", "PASS" if ok else "FAIL", out_dir / "delivery.json")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path, help="H3 shots / Drama Studio manifest / Flow or mixed clips JSON")
    parser.add_argument("--out-dir", required=True, type=Path, help="New delivery folder")
    parser.add_argument("--name", default="Film")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check input media, trims and the edit plan only")
    modes.add_argument("--test", action="store_true", help="Run FFmpeg filter graphs without delivery")
    parser.add_argument("--strict", action="store_true", help="Fail delivery on QC warnings too")
    parser.add_argument("--asr", action="store_true", help="Check dialogue with local SenseVoice")
    parser.add_argument("--baseline", type=Path, help="Optional original master for QC comparison")
    args = parser.parse_args(argv)
    try:
        return 0 if deliver(**vars(args)) else 1
    except (ValueError, OSError, KeyError, TypeError, ZeroDivisionError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
