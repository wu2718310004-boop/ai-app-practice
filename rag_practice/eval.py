# -*- coding: utf-8 -*-
"""评测：Top-1 / Top-3 命中率、无答案拒答率、平均耗时。
直接运行：python eval.py
"""
import json
import time

import rag

with open("questions.json", encoding="utf-8") as f:
    QUESTIONS = json.load(f)


def evaluate(top_k=3):
    index = rag.build_index()
    stats = {"total": 0, "top1": 0, "top3": 0, "no_answer_correct": 0,
             "no_answer_total": 0, "latency": 0.0}
    details = []
    for item in QUESTIONS:
        q = item["q"]
        expect = item["expect_doc"]
        t0 = time.perf_counter()
        hits = rag.retrieve(q, index, top_k)
        dt = (time.perf_counter() - t0) * 1000
        stats["latency"] += dt
        stats["total"] += 1
        doc_ids = [c.doc_id for _, c in hits]
        if expect is None:
            stats["no_answer_total"] += 1
            ok = len(hits) == 0
            if ok:
                stats["no_answer_correct"] += 1
            details.append((q, "无答案", "拒答" if ok else f"误答{doc_ids}", round(dt, 3)))
        else:
            top1 = doc_ids[0] == expect if doc_ids else False
            top3 = expect in doc_ids
            stats["top1"] += int(top1)
            stats["top3"] += int(top3)
            details.append((q, expect, "命中" if top3 else f"未命中{doc_ids}", round(dt, 3)))
    n = stats["total"]
    print(f"样本数: {n}")
    print(f"Top-1 命中率: {stats['top1']}/{n} = {stats['top1']/n:.1%}")
    print(f"Top-3 命中率: {stats['top3']}/{n} = {stats['top3']/n:.1%}")
    na = stats["no_answer_total"]
    if na:
        print(f"无答案拒答率: {stats['no_answer_correct']}/{na} = {stats['no_answer_correct']/na:.1%}")
    print(f"平均检索耗时: {stats['latency']/n:.3f} ms")
    print("\n明细:")
    for q, exp, res, dt in details:
        print(f"  [{dt:>6}ms] {q} | 期望 {exp} | {res}")


def threshold_experiment():
    """动手实验：加一个最低相关度阈值，观察拒答率与命中率的取舍。"""
    index = rag.build_index()
    print("\n=== 阈值实验（改这里，亲手跑一遍）===")
    for th in (0.0, 0.10, 0.15, 0.20, 0.25):
        hit = reject = 0
        for item in QUESTIONS:
            hits = rag.retrieve(item["q"], index, 3)
            best = hits[0][0] if hits else 0.0
            if item["expect_doc"] is None:
                reject += int(best < th)
            else:
                hit += int(any(c.doc_id == item["expect_doc"] for _, c in hits) and best >= th)
        print(f"阈值 {th:.2f}: 有效命中 {hit}/12, 无答案拒答 {reject}/2")
    print("结论：阈值太低无法拒答，太高会误伤正常问题——这就是检索阈值的取舍。")


if __name__ == "__main__":
    evaluate()
    threshold_experiment()
