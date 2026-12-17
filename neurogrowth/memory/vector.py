from __future__ import annotations

import hashlib
import re
import time
from typing import Any, Callable

import numpy as np

from ..storage.db import Database

_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _h(self, s: str) -> tuple[int, float]:
        d = hashlib.blake2b(s.encode(), digest_size=8).digest()
        v = int.from_bytes(d, "little")
        return v % self.dim, (1.0 if (v >> 63) & 1 else -1.0)

    def __call__(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = _TOKEN.findall(text.lower())
        for w in words:
            i, s = self._h("w:" + w)
            vec[i] += 2.0 * s
            padded = f"#{w}#"
            for j in range(len(padded) - 2):
                i, s = self._h("c:" + padded[j:j + 3])
                vec[i] += s
        n = np.linalg.norm(vec)
        return vec / n if n > 0 else vec


class EpisodicMemory:
    def __init__(self, db: Database, embedder: Callable[[str], np.ndarray] | None = None):
        self.db = db
        self.embed = embedder or HashingEmbedder()

    def add(self, kind: str, text: str, salience: float = 0.0, meta: dict[str, Any] | None = None,
            long_term: bool = False) -> int:
        emb = self.embed(text).astype(np.float32)
        return self.db.insert("episodes", ts=time.time(), kind=kind, text=text, embedding=emb.tobytes(),
                              salience=float(salience), long_term=int(long_term), meta_json=meta or {})

    def _load(self, where: str = "1=1", params: tuple = ()) -> tuple[list[dict], np.ndarray]:
        rows = self.db.all(f"SELECT * FROM episodes WHERE {where} ORDER BY id", params)
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return rows, mat

    def search(self, query: str, k: int = 5, kind: str | None = None, long_term_only: bool = False) -> list[dict]:
        clauses, params = ["1=1"], []
        if kind:
            clauses.append("kind=?")
            params.append(kind)
        if long_term_only:
            clauses.append("long_term=1")
        rows, mat = self._load(" AND ".join(clauses), tuple(params))
        if not rows:
            return []
        sims = mat @ self.embed(query)
        order = np.argsort(-sims)[:k]
        out = []
        for i in order:
            r = {k2: v for k2, v in rows[i].items() if k2 != "embedding"}
            r["similarity"] = float(sims[i])
            out.append(r)
        return out

    def deduplicate(self, threshold: float = 0.92, window: int = 2000) -> int:
        rows, mat = self._load("id > (SELECT COALESCE(MAX(id),0) FROM episodes) - ?", (window,))
        if len(rows) < 2:
            return 0
        sims = mat @ mat.T
        removed: set[int] = set()
        order = np.argsort([-r["salience"] for r in rows])
        for a in order:
            if rows[a]["id"] in removed:
                continue
            for b in np.where(sims[a] > threshold)[0]:
                rb = rows[b]
                if b != a and rb["id"] not in removed and not rb["long_term"] and rb["kind"] == rows[a]["kind"]:
                    removed.add(rb["id"])
        for rid in removed:
            self.db.execute("DELETE FROM episodes WHERE id=?", (rid,))
        return len(removed)

    def promote(self, min_salience: float) -> int:
        return self.db.execute("UPDATE episodes SET long_term=1 WHERE long_term=0 AND salience>=?", (min_salience,))

    def forget(self, older_than_s: float, max_salience: float) -> int:
        return self.db.execute("DELETE FROM episodes WHERE long_term=0 AND ts<? AND salience<?",
                               (time.time() - older_than_s, max_salience))
