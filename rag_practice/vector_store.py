# -*- coding: utf-8 -*-
"""SQLite 持久化向量存储（无第三方向量库依赖的基线实现）。

为什么需要：
- 之前语义向量在内存 numpy 矩阵里，服务重启就没了，文档也没持久化。
- 这里把 chunk 元数据 + 向量存到 SQLite，重启后仍可检索。

诚实边界：
- 这是自研最小实现，余弦相似度暴力扫描（O(N)），不是 HNSW/IVF 等 ANN 索引；
- 语料小的时候够用；数据大时应换 Qdrant/Milvus/Chroma 等专用向量库（到时只换存储层）。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


class SQLiteVectorStore:
    def __init__(self, path: str):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, title TEXT NOT NULL, "
            "text TEXT NOT NULL, embedding BLOB NOT NULL)"
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def set_meta(self, model_name: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta (key,value) VALUES ('model', ?)",
                          (model_name,))
        self.conn.commit()

    def get_meta(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"])

    def reindex(self, chunks: Sequence, vectors: np.ndarray, model_name: str) -> int:
        """全量重建索引：写 chunks + embedding(float32 归一化向量 blob)。"""
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        old_model = self.get_meta("model")
        if old_model and old_model != model_name:
            raise ValueError(f"模型不一致：库内 {old_model}，新 {model_name}；请删库重建")
        vecs = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vecs = vecs / norms
        with self.conn:
            self.conn.execute("DELETE FROM chunks")
            for c, v in zip(chunks, vecs):
                self.conn.execute(
                    "INSERT INTO chunks (chunk_id,doc_id,title,text,embedding) VALUES (?,?,?,?,?)",
                    (c.chunk_id, c.doc_id, c.title, c.text, v.tobytes()),
                )
            self.set_meta(model_name)
        return self.count()

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[Tuple[float, object]]:
        """暴力余弦检索。返回 [(score, Chunk)]（Chunk 用 SimpleNamespace 风格 avoid import loop）。"""
        rows = self.conn.execute(
            "SELECT chunk_id,doc_id,title,text,embedding FROM chunks").fetchall()
        if not rows:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        n = np.linalg.norm(q)
        q = q / n if n else q
        scored = []
        for r in rows:
            v = np.frombuffer(r["embedding"], dtype=np.float32)
            score = float(np.dot(v, q))
            scored.append((score, r["chunk_id"], r["doc_id"], r["title"], r["text"]))
        scored.sort(key=lambda x: x[0], reverse=True)

        class _Chunk:
            __slots__ = ("chunk_id", "doc_id", "title", "text")

            def __init__(self, chunk_id, doc_id, title, text):
                self.chunk_id, self.doc_id, self.title, self.text = chunk_id, doc_id, title, text

        return [(s, _Chunk(cid, did, title, text))
                for s, cid, did, title, text in scored[:top_k]]
