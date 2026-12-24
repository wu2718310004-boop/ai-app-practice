# -*- coding: utf-8 -*-
"""关键词 RAG 核心：切分 / 检索 / 回答。

只依赖 Python 标准库，便于离线运行与逐行理解。
面试时你要能讲清楚每个函数为什么这样写。
"""
import re
from dataclasses import dataclass

from corpus import DOCUMENTS


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def split_chunks(doc, max_len=60, overlap=10):
    """按句号/分号切分，过长时滑窗；保留标题作为上下文。"""
    text = doc["text"]
    parts = [p for p in re.split(r"[。；\n]", text) if p.strip()]
    chunks = []
    buf = ""
    for p in parts:
        sentence = p.strip() + "。"
        if len(buf) + len(sentence) <= max_len:
            buf += sentence
        else:
            if buf:
                chunks.append(buf)
            buf = sentence
        # 简化处理：不做严格 overlap，仅示意；企业级要考虑重叠窗口
    if buf:
        chunks.append(buf)
    return [
        Chunk(f"{doc['id']}-C{i}", doc["id"], doc["title"], c)
        for i, c in enumerate(chunks)
    ]


def build_index(documents=DOCUMENTS):
    """离线索引：把文档切成片段。返回片段列表。"""
    index = []
    for doc in documents:
        index.extend(split_chunks(doc))
    return index


def ngrams(text, n=2):
    """字符 n-gram：把中文串切成连续 n 字片段的集合。"""
    text = re.sub(r"\s+", "", text)
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def score(query, chunk, n=2):
    """词集合重叠打分：交集大小 / 查询词集合大小。"""
    q = ngrams(query, n)
    c = ngrams(chunk.title + chunk.text, n)
    if not q:
        return 0.0
    return len(q & c) / len(q)


def retrieve(query, index, top_k=3):
    """在线检索：算分，取 Top-K 正分片段。"""
    scored = [(score(query, c), c) for c in index]
    scored = [x for x in scored if x[0] > 0]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def answer(query, index, top_k=3):
    """抽取式回答（模拟生成）：拼接命中片段作为上下文。
    真实项目会把 context 连同问题送进大模型；这里离线返回便于评测。
    """
    hits = retrieve(query, index, top_k)
    if not hits:
        return {"answer": "知识库中没有找到相关内容。", "sources": [], "scores": []}
    context = "\n".join(f"- {c.text}" for _, c in hits)
    return {
        # 这里用"最相关片段"做抽取式回答，模拟 LLM 基于上下文作答
        "answer": f"依据知识库：\n{context}",
        "sources": [c.chunk_id for _, c in hits],
        "scores": [round(s, 3) for s, _ in hits],
    }
