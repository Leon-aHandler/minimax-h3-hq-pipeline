"""Offline, loopback-only knowledge browser. No static file server or CORS."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from threading import RLock, Thread
import webbrowser


_ROUTES = {"search", "stats", "refresh", "feedback", "history", "card", "problems", "stop"}
_VERDICTS = {"useful", "irrelevant", "liked", "failed", "saved"}
_FILTERS = {
    "engine": ("any", "h3", "flow"),
    "stage": ("any", "story", "opening", "directing", "camera", "acting", "production", "post", "market"),
    "purpose": ("research", "create", "execute", "diagnose"),
}
_MAX_BYTES = 32768


def _string(value, limit, required=True):
    if not isinstance(value, str) or len(value) > limit or "\0" in value:
        raise ValueError("Invalid text")
    value.encode("utf-8")  # Reject isolated surrogates before sending to SQLite.
    if required and not value.strip():
        raise ValueError("Empty text")
    return value.strip()


def _int(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Invalid number")
    return value


def _dispatch(kb, route, args):
    """All writes target known indexed IDs. Paths and configuration are never inputs."""
    if not isinstance(args, dict):
        raise ValueError("Object required")
    if route == "search":
        if args.keys() - {"query", "limit", "min_level", *_FILTERS}:
            raise ValueError("Unknown search argument")
        filters = {}
        for key, options in _FILTERS.items():
            value = args.get(key, options[0])
            if value not in options:
                raise ValueError("Unknown filter")
            filters[key] = value
        return kb.search(
            _string(args.get("query"), 512),
            limit=_int(args.get("limit", 5), 1, 20),
            min_level=_int(args.get("min_level", 0), 0, 5),
            **filters,
        )
    if route in {"card", "feedback"}:
        allowed = {"id"} if route == "card" else {"id", "revision", "verdict", "query", "note"}
        if args.keys() - allowed:
            raise ValueError("Unknown argument")
        key = _string(args.get("id"), 256)
        card = kb.get(key)
        if card is None:
            raise LookupError("Unavailable card")
        if route == "card":
            return card
        revision = _string(args.get("revision", ""), 128, False)
        if card.get("revision", "") != revision:
            raise LookupError("Stale card")
        verdict = _string(args.get("verdict"), 20)
        if verdict not in _VERDICTS:
            raise ValueError("Unknown feedback kind")
        kb.feedback(
            key,
            verdict=verdict,
            revision=revision,
            note=_string(args.get("note", ""), 500, False),
            query=_string(args.get("query", ""), 512, False),
        )
        return {"ok": True}
    if route == "history":
        if args.keys() - {"verdict", "offset"}:
            raise ValueError("Unexpected history argument")
        verdict = _string(args.get("verdict", "any"), 20)
        if verdict not in {*_VERDICTS, "review", "any"}:
            raise ValueError("Invalid history filter")
        offset = _int(args.get("offset", 0), 0, 10**8)
        rows = kb.history(limit=21, offset=offset, verdict=verdict)
        return {"items": rows[:20], "more": len(rows) > 20}
    if args:
        raise ValueError("Unexpected parameters")
    if route == "refresh":
        return kb.refresh() or kb.stats()
    if route == "problems":
        return {"items": kb.problems()}
    if route == "stats":
        return kb.stats()
    raise ValueError("Unknown route")


class _LocalServer(ThreadingHTTPServer):
    # Serialize access to the shared index, but allow idle browser connections.
    allow_reuse_address = False

    def __init__(self, kb, port):
        self.kb = kb
        self.lock = RLock()
        self.token = secrets.token_urlsafe(32)
        self.html = Path(__file__).with_name("index.html").read_text("utf-8")
        super().__init__(("127.0.0.1", port), _Handler)

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(15)
        return sock, address


class _Handler(BaseHTTPRequestHandler):
    server_version = "FilmKB"
    sys_version = ""

    def log_message(self, fmt, *args):
        # The request line may contain private material. Keep searches out of logs.
        pass

    def _send(self, code, data, nonce=None):
        self.close_connection = True
        if nonce:
            body = data.encode("utf-8")
            mime = "text/html"
            policy = (
                f"default-src 'none'; script-src 'nonce-{nonce}'; "
                f"style-src 'nonce-{nonce}'; connect-src 'self'; img-src data:; "
                "frame-ancestors 'none'; form-action 'none'; base-uri 'none'"
            )
        else:
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            mime = "application/json"
            policy = "default-src 'none'; frame-ancestors 'none'"
        try:
            self.send_response(code)
            for name, value in {
                "Content-Type": mime + "; charset=utf-8",
                "Content-Length": str(len(body)),
                "Content-Security-Policy": policy,
                "X-Frame-Options": "DENY",
                "X-Content-Type-Options": "nosniff",
                "X-DNS-Prefetch-Control": "off",
                "Referrer-Policy": "no-referrer",
                "Cross-Origin-Opener-Policy": "same-origin",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Cache-Control": "no-store",
                "Connection": "close",
            }.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            pass  # A tab can close before a long refresh completes.

    def _local(self):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0] not in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }:
            return False
        origins = self.headers.get_all("Origin", [])
        return (not origins or origins == ["http://" + hosts[0]]) and (
            self.headers.get("Sec-Fetch-Site", "none") in {"same-origin", "none"}
        )

    def do_GET(self):
        if not self._local():
            return self._send(403, {"error": "请从本机地址访问。"})
        if self.path != "/":
            return self._send(404, {"error": "没有这个页面。"})
        nonce = secrets.token_urlsafe(24)
        page = self.server.html.replace("__NONCE__", nonce).replace("__TOKEN__", self.server.token)
        self._send(200, page, nonce)

    def do_POST(self):
        token = self.headers.get("X-Film-Key", "")
        if not self._local() or not token.isascii() or not secrets.compare_digest(token, self.server.token):
            return self._send(403, {"error": "本机连接已更换，请刷新页面。"})
        route = self.path.removeprefix("/api/")
        if route not in _ROUTES or self.path != "/api/" + route:
            return self._send(404, {"error": "没有这个接口。"})
        if self.headers.get_content_type() != "application/json":
            return self._send(415, {"error": "仅接受 JSON 数据。"})
        lengths = self.headers.get_all("Content-Length", [])
        if (
            "Transfer-Encoding" in self.headers
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
            or len(lengths[0]) > 6
            or int(lengths[0]) > _MAX_BYTES
        ):
            return self._send(413, {"error": "请缩短请求内容。"})
        try:
            raw = self.rfile.read(int(lengths[0]))
            if len(raw) != int(lengths[0]):
                raise ValueError("Truncated request")
            args = json.loads(raw.decode("utf-8"))
            if route == "stop" and args == {"service": "film-kb"}:
                self._send(200, {"stopping": True})
                self.server.shutdown()
                return
            with self.server.lock:
                data = _dispatch(self.server.kb, route, args)
            self._send(200, data)
        except (ValueError, RecursionError):
            self._send(400, {"error": "请检查输入、筛选条件和卡片状态。"})
        except LookupError:
            self._send(404, {"error": "卡片已变更或移除，请重新检索。"})
        except Exception:
            # Keep private file paths and document contents out of error responses.
            self._send(500, {"error": "本机索引暂不可用，请检查索引后重试。"})


def running(port, stop=False):
    import http.client
    import re

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", "/")
        response = conn.getresponse()
        if response.status != 200 or response.getheader("Server", "").strip() != "FilmKB":
            return False
        token = re.search(rb"'X-Film-Key':'([A-Za-z0-9_-]{36,55})'", response.read(512000))
        if not token:
            return False
        if stop:
            conn.request(
                "POST",
                "/api/stop",
                b'{"service":"film-kb"}',
                {"X-Film-Key": token[1].decode(), "Content-Type": "application/json"},
            )
            return conn.getresponse().status == 200
        return True
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def serve(kb, port=8767, open_browser=False):
    """Serve until interrupted. Pass port=0 to let the OS allocate a port."""
    if open_browser and port and running(port):
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return
    with _LocalServer(kb, port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"影视制作知识库  {url}  ·  Ctrl+C 停止", flush=True)
        if open_browser:
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
