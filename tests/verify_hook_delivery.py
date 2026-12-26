"""Offline CPU A/B test of real V1 and V2 deliveries using the bundled H3 sample.

Run with python -B -X utf8 tests/verify_hook_delivery.py --out-dir runtime/hook-test
Use a new output directory each time. FILM_KB_HOME defaults to its own index there.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "samples/pass2-latent-refine-native-av.mp4"
FRAMES = 124
RATE = 48000
FPS = 24


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def fixture(run):
    # A seeded nonmusical noise bed allows direct gain measurements on A3.
    noise = np.random.default_rng(603).normal(0, 900, (6 * RATE, 2))
    with wave.open(str(run / "room-tone.wav"), "wb") as bed:
        bed.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        bed.writeframes(noise.astype("<i2").tobytes())
    doc = json.loads((ROOT / "examples/kb-post.json").read_text("utf8"))
    doc.pop("knowledge", None)  # Exercise default retrieval without a hand-written query.
    doc.update(width=640, height=360)
    doc["clips"][0].update(src=str(SOURCE), has_dialogue=True)
    doc["post"].update(room_tone={"path": "room-tone.wav", "level_db": -37},
                       optical_preset="none", color_match=False)
    return doc


def render(run, fixture_doc, version, enabled):
    from post_delivery import deliver

    doc = deepcopy(fixture_doc)
    if not enabled:
        doc["hooks"] = False
    if version == "v2":
        doc["v2"] = dict(audio=True, match=False, faces=False, temporal=False, captions=False,
                         graphics=False, masks=False, cover=False, rhythm="suggest")
    out = run / (version + ("-default" if enabled else "-off"))
    timeline = out.with_suffix(".json")
    timeline.write_text(json.dumps(doc, ensure_ascii=False), "utf8")
    require(deliver(timeline, out), f"{out.name} delivery failed")
    ir = json.loads((out / "Film.edit_ir.json").read_text("utf8"))
    require(ir["total_frames"] == FRAMES, f"{out.name} frame count changed")
    qc = out / "QC/drama-hooks.json"
    if enabled:
        report = json.loads(qc.read_text("utf8"))
        require(any(row["ref"] == "DH-FAIL-SPEECH" and row["status"] == "applied"
                    and row.get("stem") == "A3_roomtone" for row in report["results"]),
                f"{out.name} missing applied dialogue protection")
    else:
        require(not qc.exists(), f"{out.name} created a hook report despite opt-out")
    return out


def decode(out, stem):
    from post_edit import FF

    raw = subprocess.check_output([
        str(FF), "-loglevel", "error", "-i", str(out / "Film-stems" / stem),
        "-f", "f64le", "-ar", str(RATE), "-ac", "2", "-",
    ])
    samples = np.frombuffer(raw, dtype="<f8").reshape(-1, 2)
    require(len(samples) == FRAMES * RATE // FPS, f"{out.name} {stem} duration changed")
    return samples


def rms(a):
    return np.sqrt(np.mean(a * a))


def measure(off, on):
    # Ignore attack/release. Compare with the same stem before the 2.22–5.08 s
    # focus window to cancel any uniform change due to loudness normalization.
    inside = slice(120000, 220000)
    outside = slice(16000, 90000)
    result = {}
    for stem in ("A1_dialogue.wav", "A3_roomtone.wav", "master_mix.wav"):
        a, b = decode(off, stem), decode(on, stem)
        db = 20 * np.log10(rms(b[inside]) / rms(a[inside]))
        control = 20 * np.log10(rms(b[outside]) / rms(a[outside]))
        # Remove the best constant gain to detect actual waveform changes.
        residual = rms(b - a * (np.sum(a * b) / np.sum(a * a))) / rms(a)
        result[stem] = dict(in_db=db, out_db=control, local_change_db=db - control, residual=residual)
    print(on.name, result)
    require(abs(result["A3_roomtone.wav"]["local_change_db"] + 2.5) < .02, "Unexpected A3 level")
    require(result["A1_dialogue.wav"]["residual"] < .001, "Dialogue waveform changed")
    require(result["master_mix.wav"]["residual"] > .0001, "No local change reached the master")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for four deliveries")
    args = parser.parse_args()
    run = args.out_dir.resolve()
    try:
        run.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output path already exists: {run}")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    os.environ["FILM_KB_HOME"] = os.environ.get("FILM_KB_HOME") or str(run / "index")
    sys.path.insert(0, str(ROOT / "scripts"))
    from qa_media import file_hash

    result = {"sha256": file_hash(SOURCE)}
    doc = fixture(run)
    for version in ("v2", "v1"):
        off = render(run, doc, version, enabled=False)
        on = render(run, doc, version, enabled=True)
        result[version] = measure(off, on)
    require(result["sha256"] == file_hash(SOURCE), "Source changed during delivery")
    report = run / "results.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False), "utf8")
    print("PASS", report)


if __name__ == "__main__":
    main()
