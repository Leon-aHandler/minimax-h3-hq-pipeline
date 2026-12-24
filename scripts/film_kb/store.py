"""Transactional local storage. The catalog is disposable. The review journal is not."""

from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime
import json
import os
from pathlib import Path
import sqlite3
import threading
import weakref

from .ingest import digest, read_source, tokenize, check_card, FACETS
from .neural import ROOT, HOME, MODEL_ID, neural, ready

DEFAULT_LIBRARY = ROOT.parent / "movies/projects/AI短剧知识库"
PARSER = "film-kb/v2.8/" + MODEL_ID
_POOLS = weakref.WeakValueDictionary()
_POOL_LOCK = threading.RLock()


class VectorPool:
    def __init__(self, data):
        self.data = data


DDL = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents(source TEXT PRIMARY KEY, sha TEXT);
CREATE TABLE IF NOT EXISTS cards(
 n INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, source TEXT NOT NULL, stage TEXT, engine TEXT,
 level TEXT, status TEXT, rev TEXT, vecid TEXT, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS bysource ON cards(source);
CREATE INDEX IF NOT EXISTS byvec ON cards(vecid);
CREATE INDEX IF NOT EXISTS bystage ON cards(stage,engine,level,status);
CREATE INDEX IF NOT EXISTS byid ON cards(id COLLATE NOCASE);
CREATE TABLE IF NOT EXISTS refs(n INTEGER PRIMARY KEY, ref TEXT);
CREATE INDEX IF NOT EXISTS byref ON refs(ref);
CREATE TABLE IF NOT EXISTS embeddings(vecid TEXT PRIMARY KEY, embedding BLOB NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(title, passage, tags);
CREATE TABLE IF NOT EXISTS journal(
 seq INTEGER PRIMARY KEY, id TEXT, rev TEXT,title TEXT, verdict TEXT,note TEXT,query TEXT,created TEXT);
CREATE INDEX IF NOT EXISTS byfeedback ON journal(id,rev);
CREATE TABLE IF NOT EXISTS decisions(id TEXT PRIMARY KEY, rev TEXT, payload TEXT);
"""


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def pack(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def readmeta(db, k, fallback=""):
    x = db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return x[0] if x else fallback


def putmeta(db, k, v):
    db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (k, v))


def passage(c):
    # Put the actual fact before a long navigation trail.
    title = c["title"]
    if len(title) > 76:
        title = title[:30] + " " + title[-42:]
    if c["ref"] in FACETS:
        title += " · " + FACETS[c["ref"]]
    return title + "\n" + c["text"] + ("\n" + c["context"][:76] if c["context"].startswith("|") else "")


class Store:
    def __init__(self, library=None, home=None, catalog=None, *, mode="auto", auto_refresh=True):
        self.library = Path(library or os.getenv("FILM_KB_LIBRARY") or DEFAULT_LIBRARY).resolve()
        self.catalog = Path(catalog or ROOT / "knowledge").resolve()
        self.home = Path(home or os.getenv("FILM_KB_HOME") or HOME).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / "index.sqlite3"
        self.lock = threading.RLock()
        self.auto_refresh = auto_refresh
        self._loaded = False
        self._signatures = {}
        self._cache = None
        self._mode = mode
        if mode not in ("auto", "hybrid", "lexical"):
            raise ValueError("Unknown retrieval mode")
        self.dense = mode == "hybrid" or (mode == "auto" and ready())
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(DDL)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=95)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def sources(self):
        if not self.library.is_dir():
            raise FileNotFoundError(f"知识库目录不存在 {self.library}")
        for p in sorted(self.library.rglob("*.md")):
            if not p.resolve().is_relative_to(self.library) or any(
                x.startswith(".")
                or x in ("runtime", "private", "备份", "草稿", "私人笔记", "内部")
                or "前备份" in x
                for x in p.relative_to(self.library).parts
            ):
                continue
            yield p.relative_to(self.library).as_posix(), p
        if self.catalog == (ROOT / "knowledge").resolve():
            for name in (
                "google-flow-omni",
                "shared-post",
                "shared-post-v2",
                "production-upgrade",
                "h3-checkpoint",
                "h3-variants",
                "dialogue-integration",
                "dialogue-direction",
                "shot-diagnostics",
                "review-previews",
                "blender-previs-pipeline",
            ):
                p = ROOT / "docs" / (name + ".md")
                if p.is_file() and p.resolve().is_relative_to(ROOT / "docs"):
                    yield "docs/" + p.name, p
        for name in ("film_v2.json", "dialogue.json"):
            p = self.catalog / name
            if p.is_file() and p.resolve().is_relative_to(self.catalog):
                yield "knowledge/" + name, p
        for key, base in (("knowledge/cards", self.catalog / "cards"), ("local", self.home / "cards")):
            if base.is_dir():
                for p in sorted(base.glob("*.json")):
                    if not p.name.startswith(".") and p.resolve().is_relative_to(base.resolve()):
                        yield key + "/" + p.name, p

    def _scan(self, verify=False):
        docs = {}
        signatures = {}
        for key, p in self.sources():
            info = p.stat()
            sig = (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            cache = self._signatures.get(key)
            if not verify and cache and cache[0] == sig:
                sha = cache[1]
            else:
                data = p.read_bytes()
                if not data.strip():
                    raise ValueError(f"{key} 文件为空，保留上次完整索引")
                sha = digest(data)
            signatures[key] = (sig, sha)
            docs[key] = (sha, p)
        if not docs:
            raise ValueError("未发现知识原文，保留上次完整索引")
        self._signatures = signatures
        return docs

    def ensure(self):
        if self.auto_refresh or not self._loaded:
            self.refresh(_automatic=True)

    def refresh(self, force=False, *, _automatic=False):
        with self.lock, self.connect() as db:
            # Fast readers do not hold a write lock. Repeat the check under the writer lock.
            docs = self._scan(verify=not _automatic)
            today = date.today().isoformat()
            signature = digest(pack([PARSER, today, [(s, v[0]) for s, v in docs.items()]]))

            def current():
                return (
                    not force
                    and readmeta(db, "signature") == signature
                    and (not self.dense or readmeta(db, "model") == MODEL_ID)
                )

            if current():
                self._loaded = True
                if _automatic:
                    return
                return self._stats(db) | dict(changed=0, embedded=0)
            db.execute("BEGIN IMMEDIATE")
            docs = self._scan()
            signature = digest(pack([PARSER, today, [(s, v[0]) for s, v in docs.items()]]))
            if current():
                self._loaded = True
                return self._stats(db) | dict(changed=0, embedded=0)
            old = dict(db.execute("SELECT source,sha FROM documents"))
            rebuild = force or readmeta(db, "parser") != PARSER
            changed = {k for k, (h, _) in docs.items() if rebuild or old.get(k) != h}
            removed = old.keys() - docs.keys()
            for source in changed | removed:
                db.execute("DELETE FROM terms WHERE rowid IN (SELECT n FROM cards WHERE source=?)", (source,))
                db.execute("DELETE FROM refs WHERE n IN (SELECT n FROM cards WHERE source=?)", (source,))
                db.execute("DELETE FROM cards WHERE source=?", (source,))
                db.execute("DELETE FROM documents WHERE source=?", (source,))
            for source in sorted(changed):
                sha, path = docs[source]
                data = path.read_bytes()
                if digest(data) != sha:
                    raise ValueError(f"{source} 索引过程中有修改，下次查询会重新读入")
                db.execute("INSERT INTO documents VALUES(?,?)", (source, sha))
                try:
                    for c in read_source(source, data):
                        vecid = digest(MODEL_ID + "\n" + passage(c))
                        row = db.execute(
                            """INSERT INTO cards(id,source,stage,engine,level,status,rev,vecid,body)
                                    VALUES(?,?,?,?,?,?,?,?,?)""",
                            (
                                c["id"],
                                source,
                                c["stage"],
                                c["engine"],
                                c["level"],
                                c["status"],
                                c["revision"],
                                vecid,
                                pack(c),
                            ),
                        ).lastrowid
                        fields = (c["title"], c["text"], " ".join(c["tags"] + [c["ref"], c["id"]]))
                        if c["ref"]:
                            db.execute("INSERT INTO refs VALUES(?,?)", (row, c["ref"].lower()))
                        db.execute(
                            "INSERT INTO terms(rowid,title,passage,tags) VALUES(?,?,?,?)",
                            (row, *(" ".join(tokenize(t)) for t in fields)),
                        )
                except (ValueError, KeyError, TypeError, sqlite3.IntegrityError) as exc:
                    raise ValueError(f"{source} 入库失败，事务已撤销。{exc}") from exc
            self._policy(db, today)
            db.execute("DELETE FROM embeddings WHERE vecid NOT IN (SELECT vecid FROM cards)")
            added = 0
            if self.dense:
                nn = neural()
                missing = db.execute("""SELECT c.vecid,c.body FROM cards c LEFT JOIN embeddings e USING(vecid)
                             WHERE e.vecid IS NULL GROUP BY c.vecid ORDER BY length(c.body)""")
                while batch := missing.fetchmany(16):
                    vectors = nn.encode([passage(json.loads(row[1])) for row in batch])
                    db.executemany(
                        "INSERT INTO embeddings VALUES(?,?)",
                        [(r[0], v.tobytes()) for r, v in zip(batch, vectors)],
                    )
                    added += len(batch)
            for k, v in (
                ("signature", signature),
                ("updated", stamp()),
                ("parser", PARSER),
                ("model", MODEL_ID if self.dense else ""),
                ("generation", str(int(readmeta(db, "generation", "0")) + 1)),
            ):
                putmeta(db, k, v)
            self._loaded = True
            if changed or removed or added:
                self._cache = None
                putmeta(db, "vector_generation", digest(signature + readmeta(db, "generation")))
            return self._stats(db) | dict(changed=len(changed) + len(removed), embedded=added)

    def _policy(self, db, today):
        # Resolve explicit supersession first, then quarantine unresolved incompatible facts.
        decision = {r[0]: (r[1], json.loads(r[2])) for r in db.execute("SELECT * FROM decisions")}
        groups = defaultdict(list)
        dead = set()
        updates = []
        for r in db.execute("""SELECT n,body FROM cards
            WHERE source LIKE 'local/%' OR source LIKE 'knowledge/cards/%' OR id IN
            (SELECT id FROM decisions) OR status IN ('conflict','superseded','expired')"""):
            c = json.loads(r[1])
            rev, override = decision.get(c["id"], (None, {}))
            if rev == c["revision"]:
                c.update(override)
            if c.get("expires") and c["expires"] < today:
                c["status"] = "expired"
            if c["status"] == "active":
                dead.update(c.get("supersedes", []))
                if c.get("key") and "value" in c:
                    key = (c["engine"], c["stage"], json.dumps(c.get("scope", ""), sort_keys=True), c["key"])
                    groups[key].append((c["id"], json.dumps(c["value"], sort_keys=True)))
            updates.append((c["status"], c["level"], r[0]))
        db.executemany("UPDATE cards SET status=?,level=? WHERE n=?", updates)
        db.executemany("UPDATE cards SET status='superseded' WHERE id=?", ((k,) for k in dead))
        for group in groups.values():
            if len({v for i, v in group if i not in dead}) > 1:
                db.executemany(
                    "UPDATE cards SET status='conflict' WHERE id=?", [(k,) for k, _ in group if k not in dead]
                )

    def _stats(self, db):
        count = lambda table: db.execute("SELECT count(*) FROM " + table).fetchone()[0]
        return dict(
            documents=count("documents"),
            cards=count("cards"),
            vectors=count("embeddings"),
            model=readmeta(db, "model") or "FTS5",
            updated=readmeta(db, "updated"),
            feedback=count("journal"),
            conflicts=count("cards WHERE status='conflict'"),
            expired=count("cards WHERE status='expired'"),
            generation=int(readmeta(db, "generation", "0")),
            mode="hybrid" if self.dense else "lexical",
        )

    def stats(self):
        self.ensure()
        with self.connect() as db:
            return self._stats(db)

    def get(self, id):
        self.ensure()
        with self.connect() as db:
            row = db.execute("SELECT body,status,level FROM cards WHERE id=?", (id,)).fetchone()
            if not row:
                return None
            c = json.loads(row[0])
            decision = db.execute(
                "SELECT payload FROM decisions WHERE id=? AND rev=?", (id, c["revision"])
            ).fetchone()
            if decision:
                c.update(json.loads(decision[0]))
            return c | dict(status=row[1], level=row[2], score=0.0, reason="原文定位")

    def problems(self):
        self.ensure()
        with self.connect() as db:
            return [
                json.loads(row[0]) | dict(status=row[1])
                for row in db.execute(
                    "SELECT body,status FROM cards WHERE status IN ('expired','conflict','superseded','deprecated')"
                )
            ]

    def feedback(self, id, verdict, note="", query="", *, revision=None):
        if verdict not in ("useful", "irrelevant", "liked", "failed", "saved"):
            raise ValueError("未知反馈")
        if not all(isinstance(v, str) and len(v) <= 1200 for v in (note, query)):
            raise ValueError("反馈过长或格式错误")
        self.ensure()
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT rev,body FROM cards WHERE id=?", (id,)).fetchone()
            if not row:
                raise ValueError("原始条目已移除，请重新检索")
            rev, body = row
            if revision and rev != revision:
                raise ValueError("原文有变，请重新检索")
            item = dict(
                id=id,
                rev=rev,
                title=json.loads(body)["title"],
                verdict=verdict,
                note=note,
                query=query,
                created=stamp(),
            )
            db.execute(
                "INSERT INTO journal(id,rev,title,verdict,note,query,created) VALUES(?,?,?,?,?,?,?)",
                tuple(item.values()),
            )
            putmeta(db, "last_review", str(db.execute("SELECT MAX(seq) FROM journal").fetchone()[0]))
            return item

    def history(self, limit=200, offset=0, verdict="any"):
        if type(limit) != int or type(offset) != int or not 1 <= limit <= 500 or offset < 0:
            raise ValueError("请检查记录范围")
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    """SELECT j.*,CASE WHEN c.rev=j.rev THEN 1 ELSE 0 END current
               FROM journal j LEFT JOIN cards c ON j.id=c.id WHERE (?='any' OR j.verdict=?)
               ORDER BY j.seq DESC LIMIT ? OFFSET ?""",
                    (verdict, verdict, limit, offset),
                )
            ]

    def decide(self, id, revision, level, record, approval="", projects=None, status="active"):
        """Explicit CLI review only. A vote never raises a trust level."""
        if status not in ("active", "failed", "draft", "deprecated"):
            raise ValueError("不支持的审核状态")
        if not record.strip():
            raise ValueError("请给出依据")
        self.ensure()
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body FROM cards WHERE id=? AND rev=?", (id, revision)).fetchone()
            if not row:
                raise ValueError("证据版本已变化或编号无效")
            c = json.loads(row[0])
            change = dict(
                level=level,
                verification=record,
                status=status,
                approval=approval,
                projects=projects or [],
                reviewed=stamp(),
            )
            check_card(c | change | dict(evidence=c.get("evidence") or [c["source"]]))
            db.execute("INSERT OR REPLACE INTO decisions VALUES(?,?,?)", (id, revision, pack(change)))
            db.execute(
                "INSERT INTO journal(id,rev,title,verdict,note,query,created) VALUES(?,?,?,?,?,?,?)",
                (id, revision, c["title"], "review", pack(change), "", stamp()),
            )
            putmeta(db, "last_review", str(db.execute("SELECT MAX(seq) FROM journal").fetchone()[0]))
            self._policy(db, date.today().isoformat())
        return self.get(id)

    def nearest(self, db, q, limit):
        if not self.dense:
            return {}
        generation = readmeta(db, "vector_generation")
        nn = neural()
        key = (self.db_path, generation)
        if not self._cache or self._cache[0] != key:
            with _POOL_LOCK:
                item = _POOLS.get(key)
                if item is None:
                    rows = db.execute(
                        "SELECT c.n,e.embedding FROM cards c JOIN embeddings e USING(vecid) ORDER BY c.n"
                    )
                    item = VectorPool(nn.build(rows, db.execute("SELECT count(*) FROM cards").fetchone()[0]))
                    _POOLS[key] = item
                self._cache = key, item
        data = self._cache[1].data
        return nn.nearest(data, q, limit) if data[1] else {}
