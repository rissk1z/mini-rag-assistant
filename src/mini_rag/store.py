from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from mini_rag.models import DocumentSummary

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 2]


@dataclass
class RetrievedChunk:
    doc_name: str
    chunk_index: int
    text: str
    score: float


class SQLiteRAGStore:
    """Persistent SQLite (WAL) chunk store with TF-IDF cosine retrieval (zero heavy ML deps)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_name TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_name ON chunks(doc_name);")

    def upsert_document(self, doc_name: str, chunks: List[str]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_name = ?", (doc_name,))
            conn.executemany(
                "INSERT INTO chunks (doc_name, chunk_index, content, created_at) VALUES (?, ?, ?, ?)",
                [(doc_name, idx, text, now) for idx, text in enumerate(chunks)],
            )
        return len(chunks)

    def list_documents(self) -> List[DocumentSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_name, COUNT(*) AS chunks
                FROM chunks
                GROUP BY doc_name
                ORDER BY doc_name ASC
                """
            ).fetchall()
        return [DocumentSummary(doc_name=r["doc_name"], chunks=int(r["chunks"])) for r in rows]

    def search(self, query: str, *, top_k: int = 4, min_score: float = 0.12) -> List[RetrievedChunk]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        with self._connect() as conn:
            rows = conn.execute("SELECT doc_name, chunk_index, content FROM chunks").fetchall()
        if not rows:
            return []

        docs_tokens: List[Tuple[sqlite3.Row, Counter[str]]] = []
        df: Counter[str] = Counter()
        for row in rows:
            toks = tokenize(row["content"])
            tf = Counter(toks)
            docs_tokens.append((row, tf))
            for term in tf:
                df[term] += 1

        total_docs = len(docs_tokens)
        idf: Dict[str, float] = {
            term: math.log((total_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()
        }

        q_tf = Counter(query_tokens)
        q_vec: Dict[str, float] = {
            t: count * idf.get(t, math.log(total_docs + 1) + 1.0) for t, count in q_tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: List[RetrievedChunk] = []
        for row, tf in docs_tokens:
            if not tf:
                continue
            dot = 0.0
            d_norm_sq = 0.0
            for term, count in tf.items():
                w = count * idf[term]
                d_norm_sq += w * w
                if term in q_vec:
                    dot += w * q_vec[term]
            if dot <= 0.0:
                continue
            score = dot / (q_norm * (math.sqrt(d_norm_sq) or 1.0))
            if score >= min_score:
                scored.append(
                    RetrievedChunk(
                        doc_name=row["doc_name"],
                        chunk_index=int(row["chunk_index"]),
                        text=row["content"],
                        score=round(score, 4),
                    )
                )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]
