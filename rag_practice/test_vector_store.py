# -*- coding: utf-8 -*-
"""SQLite 向量存储持久化测试。"""
import numpy as np
import pytest

from semantic_rag import SemanticRetriever
from vector_store import SQLiteVectorStore


def test_sqlite_store_persists_and_searches(tmp_path):
    r = SemanticRetriever()
    db = tmp_path / "vector_store.db"
    store = SQLiteVectorStore(str(db))
    assert store.reindex(r.index, r.doc_vectors, r.model_name) == len(r.index)
    store.close()

    store2 = SQLiteVectorStore(str(db))
    try:
        assert store2.count() == len(r.index)
        assert store2.get_meta("model") == r.model_name
        qv = r._query_vector("展厅几点开放？", True)
        hits = store2.search(qv, top_k=3)
        assert hits and hits[0][1].doc_id == "D01"
        assert "展厅开放时间" in hits[0][1].text
    finally:
        store2.close()


def test_sqlite_store_model_mismatch_raises(tmp_path):
    r = SemanticRetriever()
    store = SQLiteVectorStore(str(tmp_path / "x.db"))
    store.reindex(r.index, r.doc_vectors, r.model_name)
    with pytest.raises(ValueError):
        store.reindex(r.index, r.doc_vectors, "other/model")
    store.close()
