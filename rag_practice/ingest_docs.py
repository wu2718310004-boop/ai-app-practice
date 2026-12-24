# -*- coding: utf-8 -*-
"""端到端导入：本地文档目录（txt/md/docx/pdf）→ 切分 → bge 向量 → Qdrant 本地库。

用法：
  python ingest_docs.py <文档目录> [--qdrant qdrant_docs] [--query "问题"]
"""
from __future__ import annotations

import argparse
import json

from doc_loader import load_documents_from_dir
from semantic_rag import SemanticRetriever


def ingest_directory(docs_dir: str, qdrant_path: str = "qdrant_docs") -> dict:
    docs = load_documents_from_dir(docs_dir)
    if not docs:
        raise ValueError("目录下没有受支持的文档（.txt/.md/.docx/.pdf）")
    r = SemanticRetriever(documents=docs, backend="qdrant", qdrant_path=qdrant_path)
    try:
        stats = {"docs": len(docs), "chunks": len(r.index), "qdrant_chunks": r.qdrant.count(),
                 "model": r.model_name, "qdrant_path": qdrant_path,
                 "documents": [{"id": d["id"], "title": d["title"],
                                "source_type": d.get("source_type", "")} for d in docs]}
    finally:
        r.close()
    return stats


def query_directory(docs_dir: str, question: str, qdrant_path: str = "qdrant_docs", top_k: int = 3) -> dict:
    docs = load_documents_from_dir(docs_dir)
    r = SemanticRetriever(documents=docs, backend="qdrant", qdrant_path=qdrant_path)
    try:
        refused, hits = r.retrieve_for_rag(question, top_k=top_k)
        return {"question": question, "refused": refused,
                "hits": [{"score": round(float(s), 3), "doc_id": c.doc_id,
                          "title": c.title, "chunk_id": c.chunk_id,
                          "text": c.text} for s, c in hits]}
    finally:
        r.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs_dir")
    ap.add_argument("--qdrant", default="qdrant_docs")
    ap.add_argument("--query", default="")
    args = ap.parse_args()
    stats = ingest_directory(args.docs_dir, args.qdrant)
    out = {"ingest": stats}
    if args.query:
        out["query"] = query_directory(args.docs_dir, args.query, args.qdrant)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
