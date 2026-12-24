# -*- coding: utf-8 -*-
"""扩展评测：12 篇合成文档 + 41 题（35 可答 + 6 无答案）。

运行：python eval_semantic_ext.py -> semantic_ext_report.json
用于降低“14 题小样本”偏差；仍为合成小语料，不代表生产。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from corpus_ext import DOCUMENTS_EXT
from eval_semantic import eval_mode
from semantic_rag import SemanticRetriever

HERE = Path(__file__).resolve().parent


def main():
    questions = json.loads((HERE / "questions_ext.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    r = SemanticRetriever(documents=DOCUMENTS_EXT)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"docs={len(DOCUMENTS_EXT)} chunks={len(r.index)} questions={len(questions)} load={load_s}s")
    results = []
    for mode, kw in [("keyword", None), ("semantic_raw", None),
                     ("semantic_prefix", None), ("hybrid", 0.25)]:
        res = eval_mode(r, questions, mode, kw_weight=kw or 0.25)
        results.append(res)
        label = mode + (f"(kw={kw})" if kw is not None else "")
        print(f"{label:<22} Top1 {res['top1']}/{res['answerable_total']}  "
              f"Top3 {res['top3']}/{res['answerable_total']}  平均 {res['avg_latency_ms']}ms  "
              f"无答案最高 {[x['top_score'] for x in res['no_answer_top_scores']]}")
    report = {
        "dataset": "ext", "docs": len(DOCUMENTS_EXT), "chunks": len(r.index),
        "answerable": sum(1 for q in questions if q["expect_doc"]),
        "no_answer": sum(1 for q in questions if not q["expect_doc"]),
        "model": r.model_name, "results": results,
        "note": "合成小语料扩展评测，不能当生产指标；numpy 后端",
    }
    out = HERE / "semantic_ext_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("report saved:", out)


if __name__ == "__main__":
    main()
