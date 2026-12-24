# -*- coding: utf-8 -*-
"""给 RAG 问答接入真实大模型生成（带引用、无依据先拒答）。

流程：
  question → 现有混合检索 + 词面门槛（grounded_answer）
    ├── 检索拒答 → 直接返回“没有找到可靠依据”（不调用模型，0 token）
    └── 命中片段 → 构造带编号的资料 Prompt → DeepSeek/OpenAI 兼容 chat completions
                  → 模型基于资料生成回答（要求 [编号] 引用、资料不足要说明）→ 返回 citations + usage

环境变量：
  AGENT_LLM_API_KEY（或 DEEPSEEK_API_KEY）必填
  AGENT_LLM_BASE_URL 可选，默认 https://api.deepseek.com/v1
  AGENT_LLM_MODEL    可选，默认 deepseek-chat
  RAG_LLM_MAX_TOKENS 可选，默认 300（控制成本）

边界：
语义模式：retrieval_mode=tfidf 走关键词 + TF-IDF 基线。retrieval_mode=semantic 默认使用本地 bge-small-zh-v1.5 Embedding、关键词混合排序和 Qdrant 本地持久化存储，可通过 RAG_SEMANTIC_BACKEND=numpy 回退到内存矩阵。
- 这是练习项目；不要把“接入了真实大模型生成”说成“企业级 RAG 生产系统”。
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import grounded_answer as ga


class LLMError(RuntimeError):
    """可预期的大模型调用失败。"""


# 大模型依据提示词主动拒答时的典型措辞；命中则对外标记 refused=True（仍记录 token）
_LLM_REFUSAL_MARKERS = (
    "知识库中没有找到可靠依据",
    "无法回答这个问题",
    "资料不足以回答",
    "资料中没有提到",
)


def _env_api_key() -> str:
    return os.environ.get("AGENT_LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""


class LLMRAG:
    def __init__(self, engine: Optional[ga.GroundedRAG] = None,
                 api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: Optional[str] = None, max_tokens: Optional[int] = None,
                 timeout_s: float = 45.0, temperature: float = 0.0,
                 retrieval_mode: str = "tfidf", semantic_retriever=None):
        if retrieval_mode not in ("tfidf", "semantic"):
            raise ValueError("retrieval_mode 只能是 tfidf 或 semantic")
        self.retrieval_mode = retrieval_mode
        self.semantic_retriever = semantic_retriever
        if retrieval_mode == "semantic" and self.semantic_retriever is None:
            from semantic_rag import SemanticRetriever
            backend = os.environ.get("RAG_SEMANTIC_BACKEND", "qdrant")
            qpath = os.environ.get("RAG_QDRANT_PATH") or os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "qdrant_store")
            self.semantic_retriever = SemanticRetriever(
                backend=backend, qdrant_path=(qpath if backend == "qdrant" else None))
        self.engine = engine or ga.GroundedRAG(alpha=0.5, threshold=0.25,
                                               refusal_metric="lexical", top_k=3)
        self.api_key = api_key if api_key is not None else _env_api_key()
        self.base_url = (base_url or os.environ.get("AGENT_LLM_BASE_URL")
                         or "https://api.deepseek.com/v1").rstrip("/")
        self.model = model or os.environ.get("AGENT_LLM_MODEL") or "deepseek-chat"
        self.max_tokens = int(max_tokens or os.environ.get("RAG_LLM_MAX_TOKENS") or "300")
        self.timeout_s = timeout_s
        self.temperature = temperature

    def _build_messages(self, question: str, hits) -> List[dict]:
        context_lines = []
        for i, (score, chunk) in enumerate(hits, start=1):
            context_lines.append(f"[{i}]《{chunk.title}》（chunk_id: {chunk.chunk_id}）\n{chunk.text}")
        system = (
            "你是企业知识库问答助手。只能依据用户提供的资料片段回答，"
            "不要使用资料以外的知识，不要编造。如果资料不足以回答，"
            "请直接说“知识库中没有找到可靠依据，无法回答这个问题。”"
            "回答时在相关句子后面用 [编号] 标注引用；不要输出资料中不存在的引用。"
            "回答简洁，不超过 120 字。"
        )
        user = ("资料片段：\n" + "\n\n".join(context_lines)
                + f"\n\n用户问题：{question}\n\n请依据资料回答，并标注引用编号。")
        return [{"role": "system", "content": system},
                {"role": "user", "content": user}]

    def _post(self, payload: dict) -> dict:
        """单独方法便于单元测试 mock。"""
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:  # noqa: BLE001
                pass
            raise LLMError(f"大模型接口 HTTP {exc.code}: {detail}") from None
        except urllib.error.URLError as exc:
            raise LLMError(f"大模型接口网络错误：{exc.reason}") from None
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"大模型调用失败：{exc}") from None

    def _retrieve(self, question: str):
        if self.retrieval_mode == "semantic":
            return self.semantic_retriever.retrieve_for_rag(question)
        return self.engine.retrieve(question)

    def answer(self, question: str) -> dict:
        t0 = time.perf_counter()
        refused, hits = self._retrieve(question)
        if refused or not hits:
            return {
                "question": question,
                "answer": "知识库中没有找到可靠依据，无法回答这个问题。",
                "refused": True,
                "used_llm": False,
                "retrieval": self.retrieval_mode,
                "citations": [],
                "usage": {},
                "model": None,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        if not self.api_key:
            raise LLMError("未配置 AGENT_LLM_API_KEY（或 DEEPSEEK_API_KEY），无法调用大模型生成")
        messages = self._build_messages(question, hits)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        body = self._post(payload)
        try:
            content = (body["choices"][0]["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError):
            raise LLMError("大模型返回结构异常，缺少 choices[0].message.content") from None
        usage_raw = body.get("usage") or {}
        usage = {k: usage_raw.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        llm_refused = any(marker in content for marker in _LLM_REFUSAL_MARKERS)
        citations = []
        if not llm_refused:
            for i, (score, chunk) in enumerate(hits, start=1):
                citations.append({
                    "marker": f"[{i}]", "chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id,
                    "title": chunk.title, "text": chunk.text, "score": round(float(score), 3),
                })
        return {
            "question": question,
            "answer": content,
            "refused": llm_refused,
            "used_llm": True,
            "retrieval": self.retrieval_mode,
            "model": self.model,
            "citations": citations,
            "usage": usage,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


def main():
    import sys
    args = sys.argv[1:]
    mode = "tfidf"
    if args and args[0] == "--semantic":
        mode = "semantic"
        args = args[1:]
    question = " ".join(args).strip() or "展厅几点开放？"
    rag = LLMRAG(retrieval_mode=mode)
    result = rag.answer(question)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
