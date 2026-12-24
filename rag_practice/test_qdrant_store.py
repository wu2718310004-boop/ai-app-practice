# -*- coding: utf-8 -*-
"""Qdrant 本地模式持久化测试。"""
import pytest

from semantic_rag import SemanticRetriever
from qdrant_store import QdrantVectorStore


def test_qdrant_persist_and_search(tmp_path):
    r = SemanticRetriever()
    path = tmp_path / "qdrant_data"
    store = QdrantVectorStore(str(path))
    assert store.reindex(r.index, r.doc_vectors, r.model_name) == len(r.index)
    qv = r._query_vector("展厅几点开放？", True)
    hits = store.search(qv, top_k=3)
    assert hits and hits[0][1].doc_id == "D01"
    assert "展厅开放时间" in hits[0][1].text
    score1 = hits[0][0]
    store.close()

    # 重新打开：数据持久化仍在，查询一致
    store2 = QdrantVectorStore(str(path))
    try:
        assert store2.count() == len(r.index)
        hits2 = store2.search(qv, top_k=2)
        assert hits2[0][1].doc_id == "D01"
        assert abs(hits2[0][0] - score1) < 1e-4
    finally:
        store2.close()


def test_qdrant_model_mismatch_raises(tmp_path):
    r = SemanticRetriever()
    store = QdrantVectorStore(str(tmp_path / "qdata"))
    store.reindex(r.index, r.doc_vectors, r.model_name)
    with pytest.raises(ValueError):
        store.reindex(r.index, r.doc_vectors, "other/model")
    store.close()


def test_qdrant_backend_in_semantic_retriever(tmp_path):
    path = str(tmp_path / "q_semantic")
    r = SemanticRetriever(backend="qdrant", qdrant_path=path)
    hits = r.retrieve_semantic("展厅几点开放？", top_k=3)
    assert hits and hits[0][1].doc_id == "D01"
    refused, h2 = r.retrieve_for_rag("展厅是用来干什么的？")
    assert refused is False
    assert any(c.doc_id == "D02" for _, c in h2)
    r.close()

    # 重新打开：复用已落盘的 Qdrant collection，不要求重建
    r2 = SemanticRetriever(backend="qdrant", qdrant_path=path)
    try:
        assert r2.qdrant.count() == len(r2.index)
        hits2 = r2.retrieve_semantic("展厅几点开放？", top_k=3)
        assert hits2[0][1].doc_id == "D01"
    finally:
        r2.close()
