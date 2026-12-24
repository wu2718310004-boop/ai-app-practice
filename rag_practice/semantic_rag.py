# -*- coding: utf-8 -*-
"""阶段5：真实语义检索（BAAI/bge-small-zh-v1.5 via fastembed / ONNX Runtime）。

与之前的区别：
- 之前 vector_rag.py 的“向量”是 TF-IDF 字面权重，不是语义模型。
- 这里用真实中文预训练 Embedding 模型把 query/片段编码成 512 维向量，余弦相似度排序。

做法：
  doc 片段: title + "\n" + text → bge-small-zh-v1.5 → 归一化向量
  查询: "为这个句子生成表示以用于检索相关文章：" + 问题 → 向量 → 余弦 Top-K
  hybrid: kw_weight * 关键词分(按该问题最高分归一) + (1-kw_weight) * 语义分

边界：
- 语料只有 6 篇合成文档 / 8 片段、评测集 14 题；指标仅用于学习对比，不能当生产效果。
- 无答案题在语义模型下仍可能有较高相似度；拒答仍需阈值/验证/评测，不能只靠相似度。
- 首次需要下载模型（约 92MB）并放到 models/；模型文件未随仓库提交。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from fastembed import TextEmbedding

import rag

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_CACHE = str(HERE / "models")
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class SemanticRetriever:
    def __init__(self, model_name: str = DEFAULT_MODEL,
                 cache_dir: str = DEFAULT_CACHE,
                 offline: Optional[bool] = None,
                 backend: str = "numpy",
                 qdrant_path: Optional[str] = None,
                 documents=None):
        if offline is None:
            offline = os.environ.get("HF_HUB_OFFLINE", "1") == "1"
        if backend not in ("numpy", "qdrant"):
            raise ValueError("backend 只能是 numpy 或 qdrant")
        kwargs = {"cache_dir": cache_dir}
        if offline:
            kwargs["local_files_only"] = True
        self.model_name = model_name
        self.model = TextEmbedding(model_name, **kwargs)
        self.index = rag.build_index(documents) if documents is not None else rag.build_index()
        docs = [c.title + "\n" + c.text for c in self.index]
        dv = np.asarray(list(self.model.embed(docs)), dtype=float)
        norms = np.linalg.norm(dv, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.doc_vectors = dv / norms

        self.backend = backend
        self.qdrant = None
        if backend == "qdrant":
            if not qdrant_path:
                raise ValueError("backend='qdrant' 时必须给 qdrant_path")
            from qdrant_store import QdrantVectorStore
            self.qdrant = QdrantVectorStore(qdrant_path, vector_size=self.doc_vectors.shape[1])
            meta = self.qdrant._read_meta()
            # 已落盘的库、模型一致、数量一致：直接复用，不重建
            if not (self.qdrant.count() == len(self.index) and meta.get("model") == self.model_name):
                self.qdrant.reindex(self.index, self.doc_vectors, self.model_name)

    def close(self) -> None:
        if self.qdrant is not None:
            self.qdrant.close()

    def _semantic_scores(self, qv: np.ndarray) -> np.ndarray:
        """对全部 chunk 的语义分（用于混合排序）。Qdrant 后端从向量库按全量查询取分。"""
        if self.qdrant is not None:
            hits = self.qdrant.search(qv, top_k=len(self.index))
            m = {c.chunk_id: float(s) for s, c in hits}
            return np.asarray([m.get(c.chunk_id, 0.0) for c in self.index], dtype=float)
        return self.doc_vectors @ qv

    def _query_vector(self, question: str, use_prefix: bool = True) -> np.ndarray:
        text = (QUERY_PREFIX + question) if use_prefix else question
        qv = np.asarray(list(self.model.embed([text])), dtype=float)[0]
        n = np.linalg.norm(qv)
        return qv / n if n else qv

    def retrieve_semantic(self, question: str, top_k: int = 3,
                          use_prefix: bool = True) -> List[Tuple[float, rag.Chunk]]:
        qv = self._query_vector(question, use_prefix)
        if self.qdrant is not None:
            return [(float(s), c) for s, c in self.qdrant.search(qv, top_k=top_k)]
        sims = self._semantic_scores(qv)
        order = np.argsort(sims)[::-1][:top_k]
        return [(float(sims[i]), self.index[i]) for i in order]

    def keyword_scores(self, question: str) -> np.ndarray:
        hits = rag.retrieve(question, self.index, top_k=len(self.index))
        m = {c.chunk_id: s for s, c in hits}
        return np.asarray([m.get(c.chunk_id, 0.0) for c in self.index], dtype=float)

    def retrieve_hybrid(self, question: str, top_k: int = 3,
                        kw_weight: float = 0.25) -> List[Tuple[float, rag.Chunk]]:
        sem = self._semantic_scores(self._query_vector(question, True))
        kw = self.keyword_scores(question)
        mx = kw.max()
        kw_norm = kw / mx if mx > 0 else kw
        score = kw_weight * kw_norm + (1 - kw_weight) * sem
        order = np.argsort(score)[::-1][:top_k]
        return [(float(score[i]), self.index[i]) for i in order]

    def retrieve_for_rag(self, question: str, top_k: int = 3,
                         kw_gate: float = 0.10) -> Tuple[bool, List[Tuple[float, "rag.Chunk"]]]:
        """给 LLM_RAG 用的语义检索入口：
        - 词面保底门槛很低（默认 0.10）：只拦截与问题几乎无字面交集的问题，避免明显跑题还花钱调模型；
        - 其余交给 semantic+keyword 混合排序 Top3，再由 LLM 按“资料不足就拒答”的提示生成；
        - 这样保留同义问（例：“展厅是用来干什么的？” 关键词分只有 0.111）不被误拒。
        """
        kw_top = float(self.keyword_scores(question).max()) if len(self.index) else 0.0
        if kw_top < kw_gate:
            return True, []
        return False, self.retrieve_hybrid(question, top_k=top_k, kw_weight=0.25)
