# -*- coding: utf-8 -*-
"""Qdrant 本地模式向量数据库存储（真正使用专用向量库）。

与 vector_store.py 的 SQLite 自研存储相比：
- 这里用 Qdrant（qdrant-client 1.20.1）的本地持久化模式：collection、向量点、payload 元数据、COSINE 距离检索；
- 不需要另起 Qdrant 服务端，数据存到本地目录（path），适合个人练习/小规模演示；
- 生产环境可把 QdrantClient(path=...) 换成 QdrantClient(url=..., api_key=...)。

边界：
- 只是向量库这一层；Embedding 仍由 fastembed bge-small-zh-v1.5 生成（不是 Qdrant 自带）；
- 当前 8 个片段的小样本，不代表大规模性能；Qdrant 本地模式也不是集群/高可用方案。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag import Chunk


class QdrantVectorStore:
    def __init__(self, path: str, collection_name: str = "g1_chunks",
                 vector_size: int = 512):
        self.path = str(path)
        self.collection = collection_name
        self.vector_size = int(vector_size)
        self.client = QdrantClient(path=self.path)
        meta_path = Path(self.path) / "store_meta.json"
        self.meta_path = meta_path
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    def _read_meta(self) -> dict:
        if self.meta_path.exists():
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        return {}

    def count(self) -> int:
        return int(self.client.count(self.collection).count)

    def reindex(self, chunks: Sequence[Chunk], vectors: np.ndarray, model_name: str) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        vecs = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vecs = vecs / norms
        old = self._read_meta().get("model")
        if old and old != model_name:
            raise ValueError(f"模型不一致：库内 {old}，新 {model_name}；请换新目录重建")
        # 重建 collection，避免旧点残留
        self.client.delete_collection(self.collection)
        self._ensure_collection()
        points = []
        for i, (c, v) in enumerate(zip(chunks, vecs)):
            points.append(PointStruct(
                id=i,
                vector=[float(x) for x in v],
                payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id,
                         "title": c.title, "text": c.text},
            ))
        # 小批量全部 upsert
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        self.meta_path.write_text(json.dumps({"model": model_name, "vector_size": self.vector_size,
                                               "collection": self.collection}, ensure_ascii=False),
                                  encoding="utf-8")
        return self.count()

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[Tuple[float, Chunk]]:
        q = np.asarray(query_vector, dtype=np.float32)
        n = np.linalg.norm(q)
        if n:
            q = q / n
        res = self.client.query_points(
            collection_name=self.collection,
            query=[float(x) for x in q],
            limit=top_k,
            with_payload=True,
        )
        hits: List[Tuple[float, Chunk]] = []
        for p in res.points:
            pl = p.payload or {}
            hits.append((float(p.score), Chunk(
                chunk_id=str(pl.get("chunk_id", p.id)),
                doc_id=str(pl.get("doc_id", "")),
                title=str(pl.get("title", "")),
                text=str(pl.get("text", "")),
            )))
        return hits

    def close(self) -> None:
        self.client.close()
