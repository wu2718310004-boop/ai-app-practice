# -*- coding: utf-8 -*-
"""FastAPI 服务自动化测试：pytest -q"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from app import create_app  # noqa: E402


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(str(tmp_path / "test_history.db")))


def test_health(tmp_path):
    c = make_client(tmp_path)
    r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "rag" in body["components"] and "agent" in body["components"]


def test_rag_known_question_returns_citation(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/rag/ask", json={"question": "展厅几点开放？"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert body["citations"], "应该返回引用来源"
    assert body["citations"][0]["doc_id"] == "D01"
    assert "9点" in body["answer"]
    assert "chunk_id" in body["citations"][0]


def test_rag_no_answer_refuses(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/rag/ask", json={"question": "公司食堂在哪里？"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is True
    assert body["citations"] == []
    assert "没有找到可靠" in body["answer"]


def test_agent_multi_step(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/agent/run", json={"task": "先查一下展厅开放时间，再让机器人左转"})
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["steps"] == 3
    assert [s["tool"] for s in body["trace"]] == ["search_kb", "get_device_status", "send_robot_command"]
    assert "左转" in body["answer"] and "9点" in body["answer"]


def test_agent_invalid_action_is_rejected_and_explained(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/agent/run", json={"task": "让机器人做个后空翻"})
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True  # 循环正常结束（最终回答已处理错误）
    assert body["steps"] == 3
    assert [s["tool"] for s in body["trace"]] == ["get_device_status", "send_robot_command", "get_robot_actions"]
    assert body["trace"][1]["error"], "非法动作应作为错误 observation 返回"
    assert "无法执行" in body["answer"] and "后空翻" in body["answer"]


def test_agent_optional_llm_planner_route(tmp_path, monkeypatch):
    import app as app_module

    class FakePlanner:
        api_key = "configured-for-test"

        def next_action(self, task, history, tool_schemas):
            return {"final": "模拟 LLM Agent 完成"}

    monkeypatch.setattr(app_module, "LLMPlanner", FakePlanner)
    c = make_client(tmp_path)
    r = c.post("/api/agent/run", json={"task": "查询展厅", "use_llm": True})
    assert r.status_code == 200
    assert r.json()["answer"] == "模拟 LLM Agent 完成"
    assert r.json()["steps"] == 0


def test_history_persists(tmp_path):
    c = make_client(tmp_path)
    c.post("/api/rag/ask", json={"question": "展厅几点开放？"})
    c.post("/api/agent/run", json={"task": "让机器人挥手"})
    r = c.get("/api/history", params={"limit": 10})
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 2
    assert items[0]["endpoint"] == "POST /api/agent/run"
    assert items[1]["endpoint"] == "POST /api/rag/ask"
    assert items[0]["input"] == "让机器人挥手"
    assert isinstance(items[0]["output"], dict)


def test_metrics_aggregates_local_request_logs(tmp_path, monkeypatch):
    import llm_rag

    def fake_answer(self, question):
        return {"question": question, "answer": "模拟回答 [1]",
                "refused": False, "used_llm": True,
                "citations": [{"marker": "[1]"}],
                "usage": {"total_tokens": 99}}

    monkeypatch.setattr(llm_rag.LLMRAG, "answer", fake_answer)
    c = make_client(tmp_path)
    c.post("/api/rag/ask", json={"question": "展厅几点开放？", "use_llm": True})
    c.post("/api/rag/ask", json={"question": "公司食堂在哪里？"})
    c.post("/api/agent/run", json={"task": "让机器人挥手"})

    r = c.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["requests"] == 3
    assert body["by_endpoint"]["POST /api/rag/ask"] == 2
    assert body["by_endpoint"]["POST /api/agent/run"] == 1
    assert body["llm_requests"] == 1
    assert body["refused_requests"] == 1
    assert body["total_tokens"] == 99
    assert body["avg_elapsed_ms"] >= 0


def test_metrics_includes_agent_llm_tokens(tmp_path, monkeypatch):
    import app as app_module

    class FakePlanner:
        api_key = "configured-for-test"
        total_usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}

        def next_action(self, task, history, tool_schemas):
            return {"final": "模拟 LLM Agent 完成"}

    monkeypatch.setattr(app_module, "LLMPlanner", FakePlanner)
    c = make_client(tmp_path)
    r = c.post("/api/agent/run", json={"task": "让机器人挥手", "use_llm": True})
    assert r.status_code == 200
    body = r.json()
    assert body["usage"]["total_tokens"] == 120
    m = c.get("/api/metrics").json()
    assert m["total_tokens"] == 120
    assert m["llm_requests"] == 1  # Agent 走 LLM 也计入 llm_requests


def test_validation_empty_question_422(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/api/rag/ask", json={"question": ""})
    assert r.status_code == 422


def test_rag_ask_optional_llm_uses_generator(tmp_path, monkeypatch):
    """默认离线检索不花钱；use_llm=true 时才走真实生成器（这里用假实现测路由）。"""
    import llm_rag

    captured = {}

    def fake_answer(self, question):
        captured["question"] = question
        return {"question": question, "answer": "模拟真实模型回答 [1]",
                "refused": False, "used_llm": True, "model": "fake-model",
                "citations": [{"marker": "[1]", "chunk_id": "D01-C0", "doc_id": "D01"}],
                "usage": {"total_tokens": 99}, "elapsed_ms": 1.0}

    monkeypatch.setattr(llm_rag.LLMRAG, "answer", fake_answer)
    c = make_client(tmp_path)
    r = c.post("/api/rag/ask", json={"question": "展厅几点开放？", "use_llm": True})
    assert r.status_code == 200
    body = r.json()
    assert body["used_llm"] is True
    assert captured["question"] == "展厅几点开放？"
    # 默认仍走离线 engine，不触发 LLM 假实现
    captured.clear()
    r2 = c.post("/api/rag/ask", json={"question": "展厅几点开放？"})
    assert r2.status_code == 200
    body2 = r2.json()
    assert "used_llm" not in body2
    assert captured == {}


def test_rag_ask_passes_semantic_mode(tmp_path, monkeypatch):
    import llm_rag

    captured = {}

    class FakeLLMRAG:
        def __init__(self, retrieval_mode="tfidf", **kwargs):
            captured["mode"] = retrieval_mode

        def answer(self, question):
            return {"question": question, "answer": "语义模式模拟 [1]",
                    "refused": False, "used_llm": True, "citations": [],
                    "usage": {}, "retrieval": captured["mode"]}

    monkeypatch.setattr(llm_rag, "LLMRAG", FakeLLMRAG)
    c = make_client(tmp_path)
    r = c.post("/api/rag/ask", json={"question": "展厅几点开放？", "use_llm": True, "use_semantic": True})
    assert r.status_code == 200
    assert captured["mode"] == "semantic"
    assert r.json()["retrieval"] == "semantic"


def test_agent_llm_missing_key_returns_503(tmp_path, monkeypatch):
    import app as app_module

    class FakeNoKeyPlanner:
        api_key = ""

        def next_action(self, task, history, tool_schemas):
            raise AssertionError("没有 Key 不应执行规划")

    monkeypatch.setattr(app_module, "LLMPlanner", FakeNoKeyPlanner)
    c = make_client(tmp_path)
    r = c.post("/api/agent/run", json={"task": "让机器人挥手", "use_llm": True})
    assert r.status_code == 503
    assert "AGENT_LLM_API_KEY" in r.json()["detail"]


def test_agent_llm_runtime_failure_returns_502(tmp_path, monkeypatch):
    import app as app_module

    class FailingPlanner:
        api_key = "configured-for-test"

        def next_action(self, task, history, tool_schemas):
            raise RuntimeError("模拟模型接口网络错误")

    monkeypatch.setattr(app_module, "LLMPlanner", FailingPlanner)
    c = make_client(tmp_path)
    r = c.post("/api/agent/run", json={"task": "让机器人挥手", "use_llm": True})
    assert r.status_code == 502
    assert "Agent 运行失败" in r.json()["detail"]


