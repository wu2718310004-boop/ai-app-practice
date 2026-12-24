# -*- coding: utf-8 -*-
"""LLMRAG 单测：不联网（mock _post），保护拒答不花钱、引用/usage 正确。"""
import json

import pytest

import llm_rag


def test_refusal_does_not_call_llm():
    rag = llm_rag.LLMRAG(api_key="test-key")
    calls = {"n": 0}

    def fake_post(payload):
        calls["n"] += 1
        raise AssertionError("拒答题不应该调用大模型")

    rag._post = fake_post
    res = rag.answer("公司食堂在哪里？")
    assert res["refused"] is True
    assert res["used_llm"] is False
    assert calls["n"] == 0
    assert res["citations"] == []
    assert res["usage"] == {}


def test_llm_answer_includes_citations_and_usage():
    rag = llm_rag.LLMRAG(api_key="test-key")
    captured = {}

    def fake_post(payload):
        captured["payload"] = payload
        return {
            "choices": [{"message": {"content": "展厅开放时间为工作日上午9点至下午5点[1]。"}}],
            "usage": {"prompt_tokens": 321, "completion_tokens": 18, "total_tokens": 339},
        }

    rag._post = fake_post
    res = rag.answer("展厅几点开放？")
    assert res["used_llm"] is True
    assert res["refused"] is False
    assert "9点" in res["answer"] and "[1]" in res["answer"]
    assert res["usage"] == {"prompt_tokens": 321, "completion_tokens": 18, "total_tokens": 339}
    assert res["citations"][0]["chunk_id"] == "D01-C0"
    assert res["citations"][0]["marker"] == "[1]"

    payload = captured["payload"]
    user_msg = payload["messages"][1]["content"]
    assert "资料片段" in user_msg
    assert "展厅开放时间" in user_msg
    assert "用户问题：展厅几点开放？" in user_msg
    assert payload["max_tokens"] == 300
    # 安全：Key 不得出现在提示词或消息里
    assert "test-key" not in json.dumps(payload, ensure_ascii=False)


def test_missing_key_raises_when_llm_needed():
    rag = llm_rag.LLMRAG(api_key="")
    with pytest.raises(llm_rag.LLMError):
        rag.answer("展厅几点开放？")


def test_no_answer_without_key_still_refuses():
    rag = llm_rag.LLMRAG(api_key="")
    res = rag.answer("公司食堂在哪里？")
    assert res["refused"] is True
    assert res["used_llm"] is False


def test_semantic_mode_uses_injected_retriever():
    import rag as basic_rag

    class FakeSemantic:
        def retrieve_for_rag(self, question):
            return False, [(0.91, basic_rag.Chunk("D01-C0", "D01", "展厅参观信息",
                                                   "展厅开放时间为工作日上午9点至下午5点。"))]

    llm = llm_rag.LLMRAG(api_key="test-key", retrieval_mode="semantic",
                         semantic_retriever=FakeSemantic())
    llm._post = lambda payload: {
        "choices": [{"message": {"content": "展厅开放时间是上午9点至下午5点[1]。"}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
    }
    res = llm.answer("展厅几点开放？")
    assert res["retrieval"] == "semantic"
    assert res["used_llm"] is True
    assert res["citations"][0]["doc_id"] == "D01"
    assert "9点" in res["answer"]


def test_semantic_mode_refusal_skips_llm():
    class RefusingSemantic:
        def retrieve_for_rag(self, question):
            return True, []

    llm = llm_rag.LLMRAG(api_key="test-key", retrieval_mode="semantic",
                         semantic_retriever=RefusingSemantic())
    llm._post = lambda payload: (_ for _ in ()).throw(AssertionError("不应调用模型"))
    res = llm.answer("完全无关的问题")
    assert res["refused"] is True
    assert res["used_llm"] is False
    assert res["retrieval"] == "semantic"


def test_llm_refusal_marks_refused_and_clears_citations():
    rag = llm_rag.LLMRAG(api_key="test-key")
    rag._post = lambda payload: {
        "choices": [{"message": {"content": "知识库中没有找到可靠依据，无法回答这个问题。"}}],
        "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
    }
    res = rag.answer("展厅几点开放？")
    assert res["refused"] is True
    assert res["used_llm"] is True
    assert res["citations"] == []
    assert res["usage"]["total_tokens"] == 100


def test_semantic_mode_uses_qdrant_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / "q_store"))
    llm = llm_rag.LLMRAG(api_key="test-key", retrieval_mode="semantic")
    try:
        assert llm.semantic_retriever.qdrant is not None
        llm._post = lambda payload: {
            "choices": [{"message": {"content": "展厅用于介绍企业发展、技术能力和典型应用场景[1]。"}}],
            "usage": {"prompt_tokens": 60, "completion_tokens": 12, "total_tokens": 72},
        }
        res = llm.answer("展厅是用来干什么的？")
        assert res["used_llm"] is True and res["refused"] is False
        assert res["citations"][0]["doc_id"] == "D02"
        assert "[1]" in res["answer"]
    finally:
        llm.semantic_retriever.close()
