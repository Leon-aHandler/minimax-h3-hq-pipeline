"""Isolated retrieval regression checks. No model downloads, GPU jobs or real user votes."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from film_kb import KnowledgeBase, evidence_match, missing_support, structured_score
from film_kb.ingest import check_card, read_source
from film_kb.neural import ready


def card(name="C1", **fields):
    return (
        dict(
            id=name,
            title="镜头的选择",
            stage="camera",
            engine="any",
            level="K2",
            status="active",
            evidence=["演示原件"],
            text="选择过肩镜头之前确认轴线，保留表演反应。",
            version="1",
        )
        | fields
    )


class TestLibrary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name) / "library"
        self.library.mkdir()
        self.root = self.library.parent / "db"
        self.source = self.library / "a.md"
        self.source.write_text("# 原始文档\n\n开场动作要让人看见角色的选择。\n", encoding="utf-8")
        self.cards = self.root / "cards/demo.json"
        self.cards.parent.mkdir(parents=True)
        self.kb = KnowledgeBase(self.library, self.root, self.library, mode="lexical")

    def replace(self, *cards):
        self.cards.write_text(
            json.dumps(dict(schema="film-kb/v2", cards=cards), ensure_ascii=False), encoding="utf-8"
        )

    def test_chinese_mutation_and_removed_cards(self):
        self.replace(card())
        self.assertEqual(self.kb.refresh()["changed"], 2)
        self.assertEqual(self.kb.refresh()["changed"], 0)
        hit = self.kb.search("开场")["hits"][0]
        self.assertEqual(hit["line"], 3)
        self.assertIn("选择", hit["text"])
        self.source.write_text("# 原始文档\n\n反转需要预先埋下伏笔。\n", encoding="utf-8")
        self.assertEqual(self.kb.refresh()["changed"], 1)
        self.assertIsNone(self.kb.get(hit["id"]))
        self.assertTrue(self.kb.search("反转")["hits"])
        self.source.unlink()
        self.assertTrue(self.kb.search("反转")["abstained"])

    def test_bad_document_rollback(self):
        self.replace(card())
        self.kb.refresh()
        self.cards.write_text('{"broken":', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.kb.refresh()
        with self.kb.connect() as db:
            self.assertEqual(db.execute("select count(*) from cards where id='C1'").fetchone()[0], 1)
        self.replace(card(), card())
        with self.assertRaises(ValueError):
            self.kb.refresh()

    def test_rejected_unknown_and_invalid_levels(self):
        for kwargs in [
            dict(level="K6"),
            dict(level="K3"),
            dict(level="K4", verification="实测样本记录", approval="   "),
            dict(
                level="K5",
                verification="验证记录甲乙",
                approval="用户认可记录",
                projects=["scene", " SCENE "],
            ),
            dict(status="meh"),
            dict(expires="tomorrow"),
            dict(supersedes=["C1"]),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                check_card(card(**kwargs))

    def test_scope_conflict_and_expiry(self):
        a = card(key="angle", scope=dict(scene=1, shot=2), value=3)
        b = card("C2", key="angle", scope=dict(shot=2, scene=1), value=5)
        self.replace(a, b, card("C3", expires="2020-02-02"))
        self.assertEqual(self.kb.stats()["conflicts"], 2)
        self.assertEqual(len(self.kb.problems()), 3)
        self.assertTrue(self.kb.search("过肩")["abstained"])
        self.replace(a, b | dict(supersedes=["C1"]))
        self.assertEqual(self.kb.stats()["conflicts"], 0)
        self.assertEqual(self.kb.get("C1")["status"], "superseded")
        self.assertTrue(self.kb.search("C1")["abstained"])
        self.assertEqual(self.kb.search("过肩")["hits"][0]["id"], "C2")

    def test_votes_and_version_binding(self):
        self.replace(card(engine="h3"))
        self.assertFalse(self.kb.search("过肩", engine="flow")["hits"])
        self.assertFalse(self.kb.search("过肩", stage="post")["hits"])
        self.assertFalse(self.kb.search("过肩", purpose="execute")["hits"])
        rev = self.kb.get("C1")["revision"]
        record = self.kb.search("过肩")["snapshot"]
        self.kb.feedback("C1", "liked", note="画面喜欢", revision=rev)
        self.assertNotEqual(self.kb.search("过肩")["snapshot"], record)
        self.assertEqual(self.kb.get("C1")["level"], "K2")
        self.kb.decide("C1", rev, "K5", "两项目验收证明", "已获认可的记录", ["甲", "乙"])
        hit = self.kb.search("过肩", purpose="execute")["hits"][0]
        self.assertEqual(hit["projects"], ["甲", "乙"])
        self.kb.feedback("C1", "failed", "人物漂移", revision=rev)
        self.kb.feedback("C1", "liked", revision=rev)
        self.assertFalse(self.kb.search("过肩", purpose="execute")["hits"])
        self.assertEqual(self.kb.search("过肩", purpose="diagnose")["hits"][0]["feedback"], "failed")
        self.replace(card(text="过肩镜头新版本，重排站位。"))
        self.assertEqual(self.kb.get("C1")["level"], "K2")
        self.assertEqual(self.kb.history(verdict="failed")[0]["current"], 0)
        with self.assertRaises(ValueError):
            self.kb.feedback("C1", "liked", revision=rev)

    def test_multi_reader_and_feedback(self):
        self.replace(card())
        self.kb.refresh()
        clients = [KnowledgeBase(self.library, self.root, self.library, mode="lexical") for i in range(4)]

        def once(client):
            x = client.search("过肩")["hits"][0]
            client.feedback(x["id"], "useful")
            return x["id"]

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(once, clients)), ["C1"] * 4)
        self.assertEqual(len(self.kb.history()), 4)

    def test_direct_ids_and_missing_hardware(self):
        self.replace(card("pose.look.down", status="deprecated"), card("pose.look.up"))
        self.assertTrue(self.kb.search("pose.look.down")["abstained"])
        self.assertTrue(self.kb.search("camera.invalid")["abstained"])
        c = self.kb.get("pose.look.up")
        self.assertFalse(missing_support("Omni 1.2 Flash 16:9 6 秒", c, [c]))
        self.assertFalse(missing_support("T2VA 960×544", c, [c]))
        self.assertTrue(missing_support("RTX 5090", c, [c]))

    @unittest.skipUnless(ready(), "requires local CPU weights")
    def test_real_vector_updates_and_reuse(self):
        kb = KnowledgeBase(self.library, self.root, self.library, mode="hybrid")
        self.replace(card())
        self.assertEqual(kb.refresh()["embedded"], 2)
        self.assertEqual(kb.refresh()["embedded"], 0)
        before = kb.search("过肩镜头的轴线")["hits"][0]
        self.replace(card(text="过肩镜头的焦点要保持稳定。"))
        self.assertEqual(kb.refresh()["embedded"], 1)
        after = kb.search("过肩镜头的焦点")["hits"][0]
        self.assertNotEqual(before["revision"], after["revision"])
        self.assertEqual(kb.stats()["vectors"], 2)
        self.assertEqual(kb.refresh(True)["embedded"], 0)

    def test_v2_refs(self):
        f = ROOT / "knowledge/film_v2.json"
        if not f.exists():
            self.skipTest("No film-school catalog")
        catalog = json.loads(f.read_text(encoding="utf-8-sig"))
        index = {c["ref"]: c for c in read_source("knowledge/film_v2.json", f.read_bytes())}
        for k in ("structures", "openings", "staging", "camera", "beats", "benchmarks"):
            for slug, v in catalog[k].items():
                got = index[k + "." + slug]
                self.assertEqual(got["source_ids"], v["sources"])
                self.assertIn(v["check"], got["text"])
                self.assertEqual(got["level"], "K2")
                if "checks_by_stage" in v:
                    self.assertEqual(got["film"], {"benchmark": slug})
                    self.assertIn(v["label"], got["title"])
                    for question in v["checks_by_stage"].values():
                        self.assertIn(question.strip(), got["text"])
        catalog["structures"]["choice"]["sources"] = ["missing"]
        with self.assertRaises(ValueError):
            list(read_source("knowledge/film_v2.json", json.dumps(catalog).encode()))

    def test_evidence_match_uses_problem_column_or_measured_series(self):
        query = "怎么让人看出他没听清？"
        self.assertGreater(evidence_match(query, card(text="| 主角没听清 | 把手拢在耳边 |")), 0)
        self.assertEqual(evidence_match(query, card(text="| 动作 | 主角没听清 |")), 0)
        query = "环境声抽样实际用了哪些时点？"
        match = card(stage="post", title="混音 › 环境声抽样", text="取第 1、9、15 秒。")
        self.assertGreater(evidence_match(query, match), 0)
        self.assertEqual(evidence_match(query, dict(match, text="各次测量相差 2 秒。")), 0)
        self.assertEqual(evidence_match(query, dict(match, title="混音 › 节奏安排")), 0)

    def test_episode_lookup_by_number_and_ref(self):
        data = (ROOT / "knowledge/film_v2.json").read_bytes()
        (self.library / "film_v2.json").write_bytes(data)
        for series, prefix in (("家里家外", "family"), ("盛夏芬德拉", "vertical"), ("北往", "viewpoint")):
            for n, ordinal in enumerate("一二三", 1):
                ref = f"benchmarks.{prefix}{n:02d}"
                for q in (ref, f"{series}第{n}集", f"《{series}》第{ordinal}集开场设计是什么",
                          f"《{series}》第0{n}集开场设计是什么", f"《{series}》第一部第 {n} 集开场设计"):
                    with self.subTest(q=q):
                        hits = self.kb.search(q, stage="market", purpose="create")["hits"]
                        self.assertTrue(hits)
                        self.assertEqual([c["ref"] for c in hits], [ref])

    def test_episode_title_and_edition_must_match(self):
        (self.library / "film_v2.json").write_bytes((ROOT / "knowledge/film_v2.json").read_bytes())
        hit = self.kb.search("benchmarks.viewpoint01")["hits"][0]
        self.assertGreater(structured_score("《北往》第一集", hit), 0)
        self.assertEqual(structured_score("《坐北往》第1集", hit), 0)
        for q in ("《北往》第4集开场设计", "北往第四集", "《家里家外》第二季第1集开场设计",
                  "《家里家外》第2部第一集", "《家里家外2》第1集", "家里家外2第1集", "《坐北往》第1集",
                  "《北往》第一集片酬是多少元", "《盛夏芬德拉》第三集粤语版原文是什么"):
            with self.subTest(q=q):
                self.assertTrue(self.kb.search(q, stage="market", purpose="create")["abstained"])
        self.assertEqual(self.kb.search("《北往》第一季第一集", stage="market")["hits"][0]["ref"], hit["ref"])
        self.assertTrue(self.kb.search("第一集开场", stage="opening")["hits"])
        self.replace(card(text="《纸船》第二集的机位设在门外。"))
        self.assertEqual(self.kb.search("《纸船》第2集机位", stage="camera")["hits"][0]["id"], "C1")

    def test_breakdown_rows_searchable_in_story_and_opening(self):
        (self.library / "film_v2.json").write_bytes((ROOT / "knowledge/film_v2.json").read_bytes())
        directory = self.library / "00-影视制作V2"
        directory.mkdir()
        topics = ("开场设计", "人物动机", "情绪变化", "反转铺垫", "单集结尾")
        rows = ["# 《北往》前三集拉片"]
        for ep in ("第 1 集", "第2集"):
            rows.extend([f"## {ep} · 一张饭桌", "| 拆解项 | 方法 |", "|---|---|"])
            rows.extend(f"| {topic} | 观察{ep}的一张饭桌 |" for topic in topics)
        (directory / "13-北往前三集.md").write_text("\n".join(rows), encoding="utf-8")
        for label in topics:
            stage = "opening" if label == "开场设计" else "story"
            with self.subTest(label=label):
                hits = self.kb.search("《北往》第一集" + label + "是什么", stage=stage, purpose="create")["hits"]
                self.assertEqual(hits[0]["title"], "《北往》第1集 · " + label)
                self.assertTrue(all(h["title"].startswith("《北往》第1集") for h in hits))


if __name__ == "__main__":
    unittest.main()
