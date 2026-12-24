# -*- coding: utf-8 -*-
"""带引用、带拒答、可评测的 RAG 问答（在现有混合检索基础上）。

设计要点（面试可讲）：
1. 检索：混合分 = alpha * 关键词覆盖分 + (1-alpha) * TF-IDF 向量余弦分。
2. 拒答：检索有结果 != 有依据。需要设门槛，且门槛是"取舍"：
   - refusal_metric="hybrid": 直接按混合分阈值拒绝；
   - refusal_metric="lexical": 先看词面覆盖（关键词分）是否达到门槛，达到才用混合排序作答。
3. 引用：返回每条命中的 chunk_id / 文档标题 / 片段 / 分数，答案可追溯到来源。
4. 评测：12 道可答题 + 2 道无答案题，指标为 可答题正确作答率 与 无答案拒答率。

边界（务必诚实）：
- 这里的"向量"是 TF-IDF 权重向量，不是语义 Embedding，不能理解同义/近义。
- 回答是抽取式模拟，没有真正调用大模型；接入 LLM 后仍需评测。
"""
import json
import os
import time
from dataclasses import asdict

import rag
import vector_rag as vr

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_PATH = os.path.join(HERE, "questions.json")


class GroundedRAG:
    def __init__(self, alpha=0.5, threshold=0.25, refusal_metric="lexical", top_k=3):
        if refusal_metric not in ("hybrid", "lexical"):
            raise ValueError("refusal_metric 只能是 hybrid 或 lexical")
        self.alpha = alpha
        self.threshold = threshold
        self.refusal_metric = refusal_metric
        self.top_k = top_k
        self.index = rag.build_index()
        self.matrix, self.vocab = vr.build_tfidf(self.index)

    def _lexical_top(self, question):
        hits = rag.retrieve(question, self.index, top_k=3)
        return hits[0][0] if hits else 0.0

    def retrieve(self, question):
        """返回 (是否拒答, 命中片段列表)。"""
        hits = vr.hybrid_scores(question, self.index, self.matrix, self.vocab,
                                alpha=self.alpha, top_k=max(self.top_k, 3))
        if not hits:
            return True, []
        if self.refusal_metric == "hybrid":
            if hits[0][0] < self.threshold:
                return True, []
            return False, hits[:self.top_k]
        # lexical：词面覆盖不足则拒答，够了再用混合分排序作答
        if self._lexical_top(question) < self.threshold:
            return True, []
        return False, hits[:self.top_k]

    def answer(self, question):
        refused, hits = self.retrieve(question)
        if refused:
            return {
                "question": question,
                "answer": "知识库中没有找到可靠依据，无法回答这个问题。",
                "refused": True,
                "citations": [],
            }
        top_score, top = hits[0]
        citations = [
            {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title,
             "text": c.text, "score": round(float(s), 3)}
            for s, c in hits
        ]
        return {
            "question": question,
            "answer": f"根据知识库《{top.title}》：{top.text}",
            "refused": False,
            "citations": citations,
        }


def load_questions(path=QUESTIONS_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate(alpha=0.5, threshold=0.25, refusal_metric="lexical", questions=None):
    questions = questions or load_questions()
    engine = GroundedRAG(alpha=alpha, threshold=threshold, refusal_metric=refusal_metric)
    ans_total = ans_ok = no_total = no_ok = 0
    latency = 0.0
    detail = []
    for item in questions:
        t0 = time.perf_counter()
        res = engine.answer(item["q"])
        latency += (time.perf_counter() - t0) * 1000
        expect = item["expect_doc"]
        if expect is None:
            no_total += 1
            ok = res["refused"]
            if ok:
                no_ok += 1
        else:
            ans_total += 1
            ok = (not res["refused"]) and any(c["doc_id"] == expect for c in res["citations"])
            if ok:
                ans_ok += 1
        detail.append({"q": item["q"], "type": item["type"], "expect": expect,
                       "ok": ok, "refused": res["refused"]})
    return {
        "config": {"alpha": alpha, "threshold": threshold, "refusal_metric": refusal_metric},
        "answerable": {"ok": ans_ok, "total": ans_total},
        "no_answer": {"ok": no_ok, "total": no_total},
        "avg_latency_ms": round(latency / len(questions), 4),
        "detail": detail,
    }


def main():
    configs = [
        dict(alpha=0.5, threshold=0.0, refusal_metric="hybrid"),
        dict(alpha=0.5, threshold=0.15, refusal_metric="hybrid"),
        dict(alpha=0.5, threshold=0.25, refusal_metric="hybrid"),
        dict(alpha=0.5, threshold=0.25, refusal_metric="lexical"),
        dict(alpha=0.5, threshold=0.20, refusal_metric="lexical"),
    ]
    print("配置 | 可答题正确 | 无答案拒答 | 平均耗时ms")
    report = []
    for cfg in configs:
        r = evaluate(**cfg)
        report.append(r)
        name = f"{cfg['refusal_metric']} th={cfg['threshold']}"
        print(f"{name:<22} | {r['answerable']['ok']}/{r['answerable']['total']}"
              f" | {r['no_answer']['ok']}/{r['no_answer']['total']} | {r['avg_latency_ms']}")
    out = os.path.join(HERE, "grounded_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("report saved:", out)


if __name__ == "__main__":
    main()
