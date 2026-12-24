"""Offline CPU inference. Model fetching is strictly separate from runtime."""

import hashlib
import os
from pathlib import Path
import sys
from threading import RLock

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "runtime/film-kb"
MODELS = HOME / "models"
MODEL_ID = "bge-small-zh-v1.5-int8/15b717c3/cls-256/v1"
DEPS = HOME / "deps"

FILES = {
    "encoder": (
        "Xenova/bge-small-zh-v1.5",
        "75c43b069aac4d136ba6bc1122f995fedcfd2781",
        "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
        "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    ),
    "reranker": (
        "Xenova/bge-reranker-base",
        "280bcc27a84e0b898c251e06fddb25171bd9b101",
        "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244",
        "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
    ),
}


def artifacts():
    for role, (repo, rev, model, tok) in FILES.items():
        for src, dest, digest in (
            ("tokenizer.json", "tokenizer.json", tok),
            ("onnx/model_quantized.onnx", "model.onnx", model),
        ):
            yield MODELS / role / dest, f"https://huggingface.co/{repo}/resolve/{rev}/{src}", digest


def filehash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ready():
    return all(path.is_file() for path, _, _ in artifacts())


class Neural:
    def __init__(self):
        for path, _, digest in artifacts():
            if not path.is_file() or filehash(path) != digest:
                raise ValueError(f"离线模型缺失或校验失败 {path.name}，请运行 setup_film_kb.py")
        if DEPS.is_dir() and str(DEPS) not in sys.path:
            sys.path.insert(0, str(DEPS))
        import numpy as np
        import onnxruntime as ort
        import faiss
        from tokenizers import Tokenizer

        self.np = np
        self.faiss = faiss
        self.sessions = {}
        self.threads = min(6, max(1, (os.cpu_count() or 2) // 2))
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = self.threads
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        for key in FILES:
            path = MODELS / key
            tok = Tokenizer.from_file(str(path / "tokenizer.json"))
            tok.enable_truncation(max_length=256 if key == "encoder" else 288)
            tok.enable_padding(pad_id=0 if key == "encoder" else 1)
            session = ort.InferenceSession(
                str(path / "model.onnx"), sess_options=opt, providers=["CPUExecutionProvider"]
            )
            self.sessions[key] = tok, session

    def run(self, role, texts):
        np = self.np
        tok, session = self.sessions[role]
        # Single-example tokenization avoids global Rayon worker pools alongside video jobs.
        rows = [tok.encode(*s) if isinstance(s, tuple) else tok.encode(s) for s in texts]
        width = max(len(row.ids) for row in rows)
        inputs = {}
        for spec in session.get_inputs():
            pad = int(role == "reranker" and spec.name == "input_ids")
            attr = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}[
                spec.name
            ]
            vals = [getattr(row, attr) for row in rows]
            inputs[spec.name] = np.array([v + [pad] * (width - len(v)) for v in vals], dtype=np.int64)
        return session.run(None, inputs)[0]

    def encode(self, texts):
        v = self.run("encoder", texts)[:, 0, :]
        return self.np.ascontiguousarray(
            v / self.np.maximum(self.np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
        )

    def rerank(self, query, passages):
        # Sort by length for less padding, then restore the incoming order.
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        result = [0.0] * len(order)
        for start in range(0, len(order), 6):
            ids = order[start : start + 6]
            vals = self.run("reranker", [(query[:280], passages[i]) for i in ids]).reshape(-1)
            for i, val in zip(ids, vals):
                result[i] = float(val)
        return result

    def build(self, rows, count):
        # Only vectors from SQLite are loaded. Never deserialize external FAISS indexes.
        faiss, np = self.faiss, self.np
        faiss.omp_set_num_threads(self.threads)
        if count >= 30000:
            index = faiss.IndexHNSWFlat(512, 24, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = 96
            index.hnsw.efConstruction = 120
        else:
            index = faiss.IndexFlatIP(512)
        labels = []
        while batch := rows.fetchmany(2048):
            labels.extend(r[0] for r in batch)
            array = np.frombuffer(b"".join(r[1] for r in batch), dtype=np.float32).reshape(len(batch), 512)
            index.add(array)
        return index, labels

    def nearest(self, cache, query, limit):
        index, labels = cache
        self.faiss.omp_set_num_threads(min(self.threads, 2))
        q = self.encode(["为这个句子生成表示以用于检索相关文章：" + query])
        sim, nn = index.search(q, min(limit, len(labels)))
        return {labels[i]: float(s) for s, i in zip(sim[0], nn[0]) if i >= 0}


_LOCK = RLock()
_INSTANCE = None


def neural():
    global _INSTANCE
    with _LOCK:
        if _INSTANCE is None:
            _INSTANCE = Neural()
        return _INSTANCE
