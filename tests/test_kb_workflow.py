"""CPU-only workflow boundaries. A fake local client isolates prompt and fingerprint tests."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import flow_omni as flow
from h3_checkpoint import split_graph
from h3_preflight import preflight
import kb_workflow as hook
from lint_h3_cinema import lint_h3_project
import post_delivery
from run_two_pass import build_graph
from run_two_pass_fl2va import build_fl2va_two_pass_graph


DIMS = ((960, 544), (1440, 832), 124, (1, 2))
PRIVATE = "本地检索数据，绝不能传给模型"
UNTRUSTED = "<script>alert('x')</script>" + PRIVATE
FILM = dict(
    structure="choice",
    opening="friction",
    beat="want",
    staging="opposed",
    camera="pair",
    action="A hand stops the other hand.",
)


class Client:
    def __init__(self):
        self.calls = []
        self.abstained = False
        self.message = UNTRUSTED

    def search(self, query, **kw):
        self.calls.append(dict(query=query, **kw))
        hits = [
            dict(
                id=f"kb-{k}",
                title="本地资料",
                source="v2.md",
                line=7,
                text=self.message,
                status="active",
                score=1.0,
                level=k,
            )
            for k in ("K2", "K4")
        ]
        return dict(hits=hits, abstained=self.abstained, mode="fake")


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.kb = Client()
        factory = patch.object(hook, "_database", return_value=self.kb)
        self.factory = factory.start()
        self.addCleanup(factory.stop)
        self.h3 = (ROOT / "examples/dialogue-h3.txt").read_text(encoding="utf-8")
        self.wf = flow.read(ROOT / "examples/dialogue-flow.json")

    def test_legacy_and_disabled_never_touch_kb(self):
        pending = build_graph(*DIMS, "@knowledge false\n" + self.h3)
        self.assertNotIn("knowledge_review", preflight(pending))
        self.assertEqual(build_graph(*DIMS, self.h3), pending)
        self.wf["knowledge"] = False
        jobs = flow.compile_plan(self.wf, self.base)
        self.wf.update(knowledge=True)
        self.wf["shots"][0]["knowledge"] = False
        self.assertEqual(jobs, flow.compile_plan(self.wf, self.base))
        self.assertIsNone(hook.post_review({"knowledge": False}))
        self.factory.assert_not_called()

    def test_h3_local_only_with_film_and_dialogue(self):
        source = "@film " + json.dumps(FILM) + "\n" + self.h3
        base = build_graph(*DIMS, "@knowledge false\n" + source)
        graph = build_graph(*DIMS, "@knowledge true\r\n" + source)
        self.assertEqual(json.dumps(graph), json.dumps(base))
        result = preflight(graph)
        self.assertEqual(result["film_review"], preflight(base)["film_review"])
        self.assertEqual(result["performance_review"], preflight(base)["performance_review"])
        self.assertEqual(
            {c["stage"] for c in self.kb.calls},
            {"story", "opening", "directing", "camera", "acting", "production"},
        )
        self.assertTrue(all(c["engine"] == "h3" for c in self.kb.calls))
        self.assertTrue(any("structures.choice" in c["query"] for c in self.kb.calls))
        self.assertTrue(any("camera.pair" in c["query"] for c in self.kb.calls))
        self.assertTrue(
            any("H3 文生视频 T2VA" in c["query"] and "1440×832" in c["query"] for c in self.kb.calls)
        )
        self.assertIn(PRIVATE, json.dumps(result["knowledge_review"], ensure_ascii=False))
        self.assertEqual(json.dumps(graph), json.dumps(base))
        self.assertNotIn("knowledge", json.dumps(graph))

    def test_h3_reference_graph_no_payload_leak_and_identical_signature(self):
        plain = build_fl2va_two_pass_graph(*DIMS, "@knowledge false\n" + self.h3, "a.png", keep_pass1_mp4=True)
        request = '@knowledge {"stage":"acting","query":"' + PRIVATE + '"}\n'
        graph = build_fl2va_two_pass_graph(*DIMS, request + self.h3, "a.png", keep_pass1_mp4=True)
        self.assertIn("knowledge_review", preflight(graph))
        self.assertNotIn(PRIVATE, json.dumps(graph, ensure_ascii=False))
        self.assertEqual(split_graph(graph, {}), split_graph(plain, {}))

    def test_flow_override_filter_cache_and_frozen_review(self):
        self.wf["film"] = FILM
        self.wf["knowledge"] = False
        expected = flow.compile_plan(self.wf, self.base)["desk"]
        self.wf["knowledge"] = True
        self.wf["shots"][0]["knowledge"] = dict(
            query=PRIVATE, stage="acting", purpose="research", limit=2, min_level=2
        )
        self.wf["shots"].append(dict(self.wf["shots"][0], id="alternate"))
        self.wf["total_frames"] *= 2
        snapshot = deepcopy(self.wf)
        jobs = flow.compile_plan(self.wf, self.base)
        self.assertEqual(snapshot, self.wf)
        self.assertEqual(
            self.kb.calls,
            [dict(query=PRIVATE, engine="flow", stage="acting", purpose="research", limit=2, min_level=2)],
        )
        self.factory.assert_called_once()
        self.assertEqual(jobs["desk"]["fingerprint"], expected["fingerprint"])
        self.assertEqual(jobs["desk"]["prompt"], expected["prompt"])
        self.assertNotIn("knowledge", jobs["desk"])
        sheet = jobs["desk"]["knowledge_review"]
        self.assertEqual([r["use"] for r in sheet["items"][0]["evidence"]], ["待试拍", "原场景获认可"])
        flow.prepare(self.base, self.wf, jobs)
        self.kb.message = "changed"
        next_jobs = flow.compile_plan(self.wf, self.base)
        flow.prepare(self.base, self.wf, next_jobs)
        plan = flow.read(self.base / "plan.json")
        self.assertEqual(plan["jobs"]["desk"]["knowledge_review"], sheet)
        self.assertNotIn(PRIVATE, (self.base / "prompts/desk.txt").read_text(encoding="utf-8"))
        self.assertNotIn(PRIVATE, (self.base / "timeline.json").read_text(encoding="utf-8"))
        with redirect_stdout(StringIO()):
            flow.board(self.base, plan["jobs"], "https://flow.google.com/")
        board = (self.base / "board.html").read_text(encoding="utf-8")
        self.assertIn("&lt;script&gt;", board)
        self.assertNotIn(UNTRUSTED, board)

    def test_abstain_is_not_advice(self):
        self.kb.abstained = True
        self.wf["knowledge"] = "一个没有答案的问题"
        sheet = flow.compile_plan(self.wf, self.base)["desk"]["knowledge_review"]
        self.assertTrue(sheet["items"][0]["abstained"])
        self.assertEqual(sheet["items"][0]["evidence"], [])
        self.assertIn("没有足够依据", hook.board_section(sheet))
        self.assertNotIn(PRIVATE, str(sheet))

    def test_automatic_flow_model_and_dimensions(self):
        self.wf["knowledge"] = True
        flow.compile_plan(self.wf, self.base)
        prompts = [c["query"] for c in self.kb.calls if c["stage"] == "production"]
        self.assertEqual(len(prompts), 2)
        self.assertIn("Google Flow Omni 1.2 Flash，16:9 6 秒", prompts[0])
        self.assertEqual(prompts[1], hook.creation.FOCUS_QUERY)

    def test_real_index_excludes_expired_superseded_and_unapproved_cards(self):
        from film_kb import KnowledgeBase

        local = self.base / "index"
        (local / "cards").mkdir(parents=True)
        library = self.base / "empty"
        library.mkdir()
        client = KnowledgeBase(home=local, catalog=library, library=library, mode="lexical")
        template = dict(
            title="对白处理",
            level="K2",
            status="active",
            engine="any",
            stage="acting",
            version="1",
            evidence=["自建测试"],
            text="对白处理采用生活化节奏",
        )
        cases = [
            dict(template, id="old", expires="2000-01-01"),
            dict(template, id="previous"),
            dict(template, id="current", supersedes=["previous"]),
        ]
        (local / "cards/acting.json").write_text(
            json.dumps({"schema": "film-kb/v2", "cards": cases}, ensure_ascii=False), encoding="utf-8"
        )
        with patch.object(hook, "_database", return_value=client):
            self.wf["knowledge"] = {"stage": "acting", "query": "对白处理", "limit": 5}
            report = flow.compile_plan(self.wf, self.base)["desk"]["knowledge_review"]
            self.assertEqual([r["id"] for r in report["items"][0]["evidence"]], ["current"])
            self.assertEqual(client.get("old")["status"], "expired")
            self.assertEqual(client.get("previous")["status"], "superseded")
            text = '@knowledge {"stage":"acting","query":"对白处理","purpose":"execute"}\n' + self.h3
            plan = preflight(build_graph(*DIMS, text))["knowledge_review"]
            self.assertTrue(plan["items"][0]["abstained"])
            self.assertEqual(plan["items"][0]["evidence"], [])

    def test_malformed_and_duplicate_directives(self):
        for value in (
            {"stage": "invalid"},
            {"stage": "any", "stages": ["story"]},
            {"limit": True},
            {"min_level": -1},
            {"purpose": "promote"},
            {"query": ""},
            {"no_such_field": 1},
            {"stages": []},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                preflight(build_graph(*DIMS, "@knowledge " + json.dumps(value) + "\n" + self.h3))
        for text in ("@knowledge true\n@knowledge true\n", "\n@knowledge false\n"):
            with self.assertRaises(ValueError):
                build_graph(*DIMS, text + self.h3)
        self.wf["shots"][0]["knowledge_review"] = {"spoofed": True}
        with self.assertRaises(ValueError):
            flow.compile_plan(self.wf, self.base)
        self.factory.assert_not_called()

    def test_lint_strips_before_film_and_reports_bad_settings_offline(self):
        source = "@film " + json.dumps(FILM) + "\n" + self.h3
        report = lint_h3_project({"shots": [{"prompt": "@knowledge true\n" + source}]})
        self.assertIn("film_review", report["per_shot"][0])
        invalid = '@knowledge {"stage":"oops"}\n' + source
        report = lint_h3_project({"shots": [{"prompt": invalid}]})
        self.assertIn("H3_KNOWLEDGE_INVALID", [i["code"] for i in report["issues"]])
        self.factory.assert_not_called()

    def test_post_check_local_only(self):
        timeline = ROOT / "examples/kb-post.json"
        out = self.base / "film"
        edl = dict(
            knowledge=True,
            clips=[
                dict(id="A", origin=dict(engine="h3", path="1", sha256="1")),
                dict(id="B", origin=dict(engine="flow", path="2", sha256="2")),
            ],
        )
        with (
            patch.object(post_delivery, "prepare", return_value=edl),
            patch.object(post_delivery.post_edit, "conform") as conform,
            redirect_stdout(StringIO()) as log,
        ):
            self.assertTrue(post_delivery.deliver(timeline, out, check=True))
        self.assertEqual(self.kb.calls[0]["engine"], "any")
        self.assertEqual(self.kb.calls[0]["stage"], "post")
        self.assertIn(PRIVATE, log.getvalue())
        self.assertNotIn("knowledge", conform.call_args.kwargs["prepared_edl"])
        self.assertNotIn(PRIVATE, str(conform.call_args))
        self.assertFalse(out.exists())

    def test_post_qc_has_separate_review(self):
        out = self.base / "film"
        edl = dict(
            knowledge="字幕与口型同步", clips=[dict(id="A", origin=dict(engine="h3", path="1", sha256="1"))]
        )

        def fake_qa(ir, folder, **kwargs):
            folder.mkdir()
            return dict(ok=True, warnings=[], errors=[])

        with (
            patch.object(post_delivery, "prepare", return_value=edl),
            patch.object(post_delivery.post_edit, "conform"),
            patch.object(post_delivery, "file_hash", return_value="1"),
            patch.object(
                post_delivery.post_nle, "export_all", return_value=dict(validation=dict(ok=True, errors=[]))
            ),
            patch.object(post_delivery.post_qa, "run_delivery_qa", side_effect=fake_qa),
            redirect_stdout(StringIO()),
        ):
            self.assertTrue(post_delivery.deliver(ROOT / "examples/kb-post.json", out))
        self.assertIn(PRIVATE, (out / "QC/knowledge-review.json").read_text(encoding="utf-8"))
        self.assertNotIn(PRIVATE, (out / "delivery.json").read_text(encoding="utf-8"))

    def test_post_v2_inherits_review_and_check_does_not_write(self):
        out = self.base / "film-v2"
        with patch("post_v2.deliver_v2", return_value=True) as deliver, redirect_stdout(StringIO()) as log:
            self.assertTrue(post_delivery.deliver(ROOT / "examples/kb-post.json", out, v2=True, check=True))
        self.assertEqual(self.kb.calls[0]["engine"], "h3")
        self.assertTrue(deliver.call_args.kwargs["check"])
        self.assertNotIn(PRIVATE, str(deliver.call_args))
        self.assertIn(PRIVATE, log.getvalue())
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
