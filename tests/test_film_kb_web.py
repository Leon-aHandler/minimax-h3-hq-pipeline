"""Loopback HTTP contract. No models, filesystem updates or production index."""

import http.client
import json
from pathlib import Path
import re
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from film_kb.web import _LocalServer


class DemoIndex:
    def __init__(self):
        self.rows = []
        self.updates = 0

    def stats(self):
        return dict(
            documents=40,
            cards=876,
            vectors=876,
            updated="2026-12-23T00:12:13+08:00",
            model="CPU · 本地检索",
            feedback=len(self.rows),
            conflicts=1,
            expired=1,
        )

    def refresh(self):
        self.updates += 1

    def get(self, key):
        if key != "S01":
            return None
        return dict(
            id=key,
            source="02-剧本与分镜/从选题到分镜.md",
            title="从选题到分镜 · 把题材写成一场戏",
            text="给犹豫找一个动作。母亲准许搬走桌椅，却单独留下裁缝剪。",
            line=11,
            level="K2",
            status="draft",
            score=2.3,
            stage="story",
            engine="any",
            context="<img src=x onerror=alert(1)>",
            reason="中文分词",
            tags=["开场"],
            revision="v1",
            evidence=["javascript:alert(1)", "https://example.com/ref", "./asset"],
        )

    def search(self, query, **args):
        if query == "unavailable":
            raise RuntimeError("Private path to file")
        matches = [] if query == "none" else [self.get("S01")]
        return dict(hits=matches, abstained=not matches, elapsed_ms=59, mode="hybrid")

    def feedback(self, key, **args):
        args["rev"] = args.pop("revision")
        self.rows.append(dict(id=key, title="检索记录", created="2026-12-23T00:12:13+08:00", **args))

    def history(self, limit=200, offset=0, verdict="any"):
        return [row for row in self.rows if verdict in ("any", row["verdict"])][offset : offset + limit]

    def problems(self):
        return [dict(self.get("S01"), status="conflict")]


class WebContract(unittest.TestCase):
    def setUp(self):
        self.index = DemoIndex()
        self.server = _LocalServer(self.index, 0)
        self.host = f"127.0.0.1:{self.server.server_port}"
        thread = threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, path="/", payload=None, **override):
        conn = http.client.HTTPConnection(self.host, timeout=4)
        headers = {
            "X-Film-Key": self.server.token,
            "Origin": "http://" + self.host,
            "Content-Type": "application/json",
            **override,
        }
        body = json.dumps(payload).encode() if payload is not None else None
        try:
            conn.request("POST" if body else "GET", path, body=body, headers=headers)
            res = conn.getresponse()
            return res.status, dict(res.getheaders()), res.read().decode("utf-8")
        finally:
            conn.close()

    def test_home_and_card(self):
        code, headers, page = self.request()
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.assertEqual(code, 200)
        nonce = re.search(r'<script nonce="([^"]+)"', page).group(1)
        self.assertIn("nonce-" + nonce, headers["Content-Security-Policy"])
        self.assertNotIn(nonce, self.request()[2])
        self.assertNotIn("innerHTML", page)
        self.assertIn(self.server.token, page)
        result = json.loads(self.request("/api/search", {"query": "开场"})[2])
        self.assertEqual(result["hits"][0]["id"], "S01")
        self.assertIn("裁缝剪", self.request("/api/card", {"id": "S01"})[2])
        self.assertTrue(json.loads(self.request("/api/search", {"query": "none"})[2])["abstained"])
        self.assertEqual(self.request("/api/refresh", {})[0], 200)
        self.assertEqual(self.index.updates, 1)
        self.assertEqual(
            self.request("/api/feedback", {"id": "S01", "revision": "v1", "verdict": "saved"})[0], 200
        )
        self.assertEqual(json.loads(self.request("/api/stats", {})[2])["feedback"], 1)
        self.assertIn("saved", self.request("/api/history", {})[2])
        self.assertIn("conflict", self.request("/api/problems", {})[2])
        self.assertEqual(self.request("/api/history", {"offset": -1})[0], 400)

    def test_history_pagination(self):
        for i in range(25):
            self.index.feedback("S01", revision="v1", verdict="saved", note=str(i))
        self.index.feedback("S01", revision="v1", verdict="liked")
        first = json.loads(self.request("/api/history", {"verdict": "saved"})[2])
        second = json.loads(self.request("/api/history", {"verdict": "saved", "offset": 20})[2])
        self.assertEqual((len(first["items"]), first["more"]), (20, True))
        self.assertEqual((len(second["items"]), second["more"]), (5, False))
        self.assertEqual(second["items"][0]["note"], "20")

    def test_same_origin_and_input_validation(self):
        for bad in [
            {"Host": "example.com"},
            {"Origin": "null"},
            {"Origin": "https://example.com"},
            {"Sec-Fetch-Site": "cross-site"},
            {"X-Film-Key": "wrong"},
        ]:
            self.assertEqual(self.request("/api/refresh", {}, **bad)[0], 403)
        self.assertEqual(self.request("/api/refresh", {}, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("/api/refresh", {"path": "../elsewhere"})[0], 400)
        self.assertEqual(self.index.updates, 0)
        self.assertEqual(self.request("/../config/paths.local.json")[0], 404)
        for args in [
            {"query": ""},
            {"query": "x" * 513},
            {"query": "x", "stage": "bogus"},
            {"query": "x", "min_level": True},
            {"query": "x", "limit": 200},
        ]:
            self.assertEqual(self.request("/api/search", args)[0], 400)
        self.assertEqual(self.request("/api/search", {"query": "x" * 32768})[0], 413)
        self.assertEqual(self.request("/api/feedback", {"id": "../foo", "verdict": "saved"})[0], 404)
        self.assertEqual(
            self.request("/api/feedback", {"id": "S01", "revision": "v1", "verdict": "publish"})[0], 400
        )
        self.assertEqual(
            self.request("/api/feedback", {"id": "S01", "verdict": "liked", "revision": "stale"})[0], 404
        )
        self.assertFalse(self.index.rows)
        code, _, error = self.request("/api/search", {"query": "unavailable"})
        self.assertEqual(code, 500)
        self.assertNotIn("Private path", error)
        self.assertEqual(self.request("/api/stats", {})[0], 200)


if __name__ == "__main__":
    unittest.main()
