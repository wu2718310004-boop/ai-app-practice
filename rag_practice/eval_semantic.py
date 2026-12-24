# -*- coding: utf-8 -*-
"""真实语义检索评测：bge-small-zh-v1.5 vs 关键词 vs 语义+关键词混合。

运行：python eval_semantic.py
写报告：semantic_report.json
注意：12 道可答题 + 2 道无答案题（合成语料）；仅内部学习对比，不能当生产指标。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import rag
from semantic_rag import SemanticRetriever

HERE = Path(__file__).resolve().parent


def load_questions():
    with open(HERE / "questions.json", encoding="utf-8") as f:
        return json.load(f)


def eval_mode(retriever: SemanticRetriever, questions, mode: str, kw_weight: float = 0.25):
    top1 = top3 = 0
    ans_total = no_total = no_high = 0
    latency = 0.0
    no_answer_top = []
    misses = []
    for it in questions:
        t0 = time.perf_counter()
        if mode == "semantic_prefix":
            hits = retriever.retrieve_semantic(it["q"], top_k=3, use_prefix=True)
        elif mode == "semantic_raw":
            hits = retriever.retrieve_semantic(it["q"], top_k=3, use_prefix=False)
        elif mode == "hybrid":
            hits = retriever.retrieve_hybrid(it["q"], top_k=3, kw_weight=kw_weight)
        elif mode == "keyword":
            hits = rag.retrieve(it["q"], retriever.index, top_k=3)
        else:
            raise ValueError(mode)
        latency += (time.perf_counter() - t0) * 1000
        docs = [c.doc_id for _, c in hits]
        if it["expect_doc"] is None:
            no_total += 1
            no_answer_top.append({"q": it["q"], "top_score": round(float(hits[0][0]) if hits else 0.0, 3)})
        else:
            ans_total += 1
            if docs and docs[0] == it["expect_doc"]:
                top1 += 1
            else:
                misses.append({"q": it["q"], "expect": it["expect_doc"], "got": docs[:3]})
            if it["expect_doc"] in docs:
                top3 += 1
    return {
        "mode": mode, "kw_weight": kw_weight if mode == "hybrid" else None,
        "answerable_total": ans_total, "top1": top1, "top3": top3,
        "no_answer_total": no_total, "avg_latency_ms": round(latency / len(questions), 2),
        "no_answer_top_scores": no_answer_top, "top1_misses": misses,
    }


def main():
    questions = load_questions()
    t0 = time.perf_counter()
    retriever = SemanticRetriever()
    load_s = round(time.perf_counter() - t0, 2)
    print(f"模型加载（首次含从磁盘加载）：{load_s}s ；片段数 {len(retriever.index)}")

    results = []
    for mode, kw in [("keyword", None), ("semantic_raw", None), ("semantic_prefix", None), ("hybrid", 0.25)]:
        r = eval_mode(retriever, questions, mode, kw_weight=kw or 0.25)
        results.append(r)
        label = mode + (f"(w_kw={kw})" if kw is not None else "")
        print(f"{label:<24} Top1 {r['top1']}/{r['answerable_total']}  "
              f"Top3 {r['top3']}/{r['answerable_total']}  平均 {r['avg_latency_ms']}ms  "
              f"无答案最高分 {[x['top_score'] for x in r['no_answer_top_scores']]}")

    report = {"model": retriever.model_name, "load_seconds": load_s,
              "corpus_docs": 6, "chunks": len(retriever.index), "questions": len(questions),
              "results": results}
    out = HERE / "semantic_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("report saved:", out)


if __name__ == "__main__":
    main()
