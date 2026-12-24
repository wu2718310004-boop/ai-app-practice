# -*- coding: utf-8 -*-
"""端到端文档导入 → Qdrant：测试。"""
from ingest_docs import ingest_directory, query_directory


def test_ingest_md_and_txt_to_qdrant_and_query(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "展厅参观.md").write_text(
        "# 展厅参观\n展厅开放时间为工作日上午9点至下午5点。访客需要在前台登记。\n",
        encoding="utf-8")
    (docs_dir / "机器人说明.txt").write_text(
        "机器人支持站立、坐下、前进、后退、左转、右转和挥手等动作。", encoding="utf-8")
    qpath = str(tmp_path / "qdrant_docs")

    stats = ingest_directory(str(docs_dir), qpath)
    assert stats["docs"] == 2
    assert stats["chunks"] >= 2
    assert stats["qdrant_chunks"] == stats["chunks"]
    assert stats["model"] == "BAAI/bge-small-zh-v1.5"

    res = query_directory(str(docs_dir), "展厅几点开放？", qpath)
    assert res["refused"] is False
    assert res["hits"] and "9点" in res["hits"][0]["text"]
