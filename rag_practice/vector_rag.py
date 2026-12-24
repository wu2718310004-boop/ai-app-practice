# -*- coding: utf-8 -*-
"""阶段2：向量检索基线（TF-IDF 权重 + 余弦相似度）+ 混合检索。

注意：这里用 TF-IDF 是为了离线可执行、可逐行理解。
它不是语义向量（Embedding），不能理解同义/语义相似；
真正的语义检索要用 Embedding 模型（如 text2vec、bge），
面试时务必说清这个边界。
"""
import math
import re
from collections import Counter

import numpy as np

import rag


def tokenize(text, n=2):
    """字符 n-gram 作为词项（与 rag.py 保持一致，便于对比）。"""
    text = re.sub(r"\s+", "", text)
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def build_tfidf(index, n=2):
    """离线构建 TF-IDF 矩阵。
    TF = 词项在文档中出现的频率；IDF = log(总文档数/(含该词的文档数+1))。
    """
    docs_tokens = [tokenize(c.title + c.text, n) for c in index]
    n_docs = len(docs_tokens)
    df = Counter()
    for toks in docs_tokens:
        df.update(set(toks))
    vocab = {t: i for i, t in enumerate(df)}
    matrix = np.zeros((n_docs, len(vocab)), dtype=float)
    for di, toks in enumerate(docs_tokens):
        tf = Counter(toks)
        for term, count in tf.items():
            idf = math.log(n_docs / (df[term] + 1)) + 1
            matrix[di, vocab[term]] = count * idf
    # 行归一化，便于直接点积算余弦
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    matrix = matrix / norms
    return matrix, vocab


def vector_query(query, matrix, vocab, n=2):
    """把查询转成同一词表下的 TF-IDF 向量（查询的 IDF 用训练集的）。"""
    toks = tokenize(query, n)
    vec = np.zeros(len(vocab), dtype=float)
    for t in toks:
        if t in vocab:
            vec[vocab[t]] += 1
    norm = np.linalg.norm(vec)
    if norm:
        vec = vec / norm
    return vec


def retrieve_vector(query, index, matrix, vocab, top_k=3):
    """向量检索：余弦相似度 = 归一化向量点积。"""
    qv = vector_query(query, matrix, vocab)
    sims = matrix @ qv
    order = np.argsort(sims)[::-1][:top_k]
    return [(float(sims[i]), index[i]) for i in order if sims[i] > 0]


def hybrid_scores(query, index, matrix, vocab, alpha=0.5, top_k=5):
    """混合检索：关键词分 * alpha + 向量分 * (1-alpha)。
    alpha 越大越偏关键词；亲手改 alpha 看效果。
    """
    vec_hits = retrieve_vector(query, index, matrix, vocab, top_k=top_k)
    vec_map = {c.chunk_id: s for s, c in vec_hits}
    kw_hits = rag.retrieve(query, index, top_k=top_k)
    kw_map = {c.chunk_id: s for s, c in kw_hits}
    all_ids = set(vec_map) | set(kw_map)
    combined = []
    for cid in all_ids:
        s = alpha * kw_map.get(cid, 0.0) + (1 - alpha) * vec_map.get(cid, 0.0)
        chunk = next(c for c in index if c.chunk_id == cid)
        combined.append((s, chunk))
    combined.sort(key=lambda x: x[0], reverse=True)
    return combined[:top_k]
