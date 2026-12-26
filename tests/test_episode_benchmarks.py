"""Offline round trip for episode reviews on the original vertical photo-shop lesson."""
from html import escape
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from film_lesson import compile_lesson
from film_school import library
import flow_omni as flow
from h3_preflight import preflight
from run_two_pass import build_graph


SERIES = {"family": "家里家外", "vertical": "盛夏芬德拉", "viewpoint": "北往"}
STAGES = {"opening", "motive", "emotion", "setup", "ending"}


def compile_project(project, root):
    files = compile_lesson(project)
    review = json.loads(files["review.json"])
    h3 = review["h3"]
    graphs = {
        row["id"]: build_graph(h3["pass1"], h3["pass2"], h3["frames"], (1, 2), files[row["h3_prompt"]])
        for row in review["shots"]
    }
    wf = json.loads(files["flow.json"])
    jobs = flow.compile_plan(wf, root, look_bible=wf["look_bible"])
    return graphs, wf, jobs


class EpisodeBenchmarkTests(unittest.TestCase):
    def test_reviews_stay_local_for_dialogue_and_silent_shots(self):
        project = flow.read(ROOT / "examples/film-school-portrait-silent-offer.json")
        shots = project["shots"]
        # Give each episode one dialogue shot and one silent reaction.
        self.assertEqual(["speech" in shot for shot in shots], [True, False] * 3)
        for shot in shots:
            shot["film"].pop("benchmark", None)
        with tempfile.TemporaryDirectory() as tmp:
            original, _, baseline = compile_project(project, Path(tmp))
            for prefix, title in SERIES.items():
                root = Path(tmp) / prefix
                keys = [f"{prefix}{episode:02d}" for episode in (1, 2, 3) for _ in range(2)]
                for shot, key in zip(shots, keys):
                    shot["film"]["benchmark"] = key
                graphs, wf, jobs = compile_project(project, root)
                flow.prepare(root, wf, jobs)
                frozen = flow.read(root / "plan.json")["jobs"]
                flow.board(root, frozen, "https://flow.google.com/")
                articles = (root / "board.html").read_text("utf-8").split("<article>")[1:]
                self.assertEqual(len(articles), len(shots))
                for shot, key, article in zip(shots, keys, articles):
                    sid = shot["id"]
                    with self.subTest(benchmark=key, shot=sid):
                        rule = library()["benchmarks"][key]
                        self.assertIn(title, rule["label"])
                        self.assertIn(f"第{int(key[-2:])}集", rule["label"])
                        stages = rule["checks_by_stage"]
                        self.assertEqual(set(stages), STAGES)
                        report = preflight(graphs[sid])
                        self.assertEqual(report["warnings"], [])
                        sheet = report["film_review"]
                        self.assertEqual(sheet["benchmark"], key)
                        self.assertEqual(sheet, frozen[sid]["film_review"])
                        self.assertTrue(set(rule["sources"]) <= set(sheet["sources"]))
                        for source in rule["sources"]:
                            self.assertIn(escape(source), article)
                        checks = "\n".join(sheet["checks"])
                        for item in [rule["label"], rule["check"], *stages.values()]:
                            self.assertTrue(item.strip())
                            self.assertIn(item, checks)
                            self.assertIn(escape(item), article)

                        h3_text = graphs[sid]["5"]["inputs"]["prompt"]
                        flow_text = (root / f"prompts/{sid}.txt").read_text("utf-8").strip()
                        preflight(original[sid])  # Compare both sides after automatic hook direction.
                        self.assertEqual(h3_text, original[sid]["5"]["inputs"]["prompt"])
                        self.assertEqual(flow_text, frozen[sid]["prompt"])
                        self.assertEqual(flow_text, baseline[sid]["prompt"])
                        self.assertIn(f'>{escape(flow_text)}</textarea>', article)
                        self.assertEqual(frozen[sid]["fingerprint"], baseline[sid]["fingerprint"])
                        for private in [*SERIES.values(), key, rule["check"], *stages.values(), *rule["sources"]]:
                            self.assertNotIn(private, h3_text)
                            self.assertNotIn(private, flow_text)


if __name__ == "__main__":
    unittest.main()
