# -*- coding: utf-8 -*-
"""对比评测：关键词检索 vs TF-IDF向量检索 vs 混合检索。
运行：python eval_vector.py
"""
import json
import time

import rag
import vector_rag as vr

with open("questions.json", encoding="utf-8") as f:
    QUESTIONS = json.load(f)


def run(name, retrieve_fn, index):
    top1 = top3 = reject = na_total = 0
    latency = 0.0
    for item in QUESTIONS:
        t0 = time.perf_counter()
        hits = retrieve_fn(item["q"], index)
        latency += (time.perf_counter() - t0) * 1000
        doc_ids = [c.doc_id for _, c in hits]
        if item["expect_doc"] is None:
            na_total += 1
            reject += int(len(hits) == 0)
        else:
            top1 += int(bool(doc_ids) and doc_ids[0] == item["expect_doc"])
            top3 += int(item["expect_doc"] in doc_ids)
    n = len(QUESTIONS)
    print(f"{name:<24} Top1 {top1:>2}/{n-2}  Top3 {top3:>2}/{n-2}  "
          f"拒答 {reject}/{na_total}  平均 {latency/n:.4f}ms")


def main():
    index = rag.build_index()
    matrix, vocab = vr.build_tfidf(index)
    print(f"片段数 {len(index)}, 词表大小 {len(vocab)}\n")

    run("关键词(2gram重叠)", lambda q, i: rag.retrieve(q, i, 3), index)
    run("TF-IDF向量(余弦)", lambda q, i: vr.retrieve_vector(q, i, matrix, vocab, 3), index)
    for alpha in (0.3, 0.5, 0.7):
        run(f"混合 alpha={alpha}",
            lambda q, i, a=alpha: vr.hybrid_scores(q, i, matrix, vocab, a, 3), index)

    print("\n=== 关键观察 ===")
    print("1) 向量检索能按 TF-IDF 权重区分常见词与关键词，但仍是字面匹配，不懂语义同义。")
    print("2) 混合检索结合两者，通常比单一检索更稳；alpha 需按真实问题分布调。")
    print("3) 无答案拒答仍依赖阈值；真正语义同义要靠 Embedding 模型（下一阶段）。")


if __name__ == "__main__":
    main()
