# -*- coding: utf-8 -*-
"""AI 应用练习服务（FastAPI）：对外提供问答/Agent 接口，SQLite 记录请求。

用途：把已验证的 RAG 问答与 Agent 工具调用练习包成真实可访问的 HTTP 服务，
补齐 AI 应用开发岗的"后端接口 + 日志/持久化 + 自动化测试"证据。

边界（必须诚实）：
- 问答：默认离线接口走关键词 + TF-IDF 基线。use_llm=true 可选真实大模型，配合 use_semantic=true 时走本地 Embedding、关键词混合检索和 Qdrant 本地持久化存储。
- Agent：默认使用 RulePlanner（规则规划器）；use_llm=true 使用独立练习中已实测的 LLMPlanner（OpenAI 兼容工具调用），无 Key 返回 503。
- 无鉴权/CORS 加固/并发压测：仅供本地演示，不对公网开放。
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parent
for _d in ("rag_practice", "agent_practice"):
    _p = str(PROJECTS / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grounded_answer as ga  # noqa: E402
import llm_rag  # noqa: E402
from agent import Agent  # noqa: E402
from planners import LLMPlanner, RulePlanner  # noqa: E402
from tools import make_registry  # noqa: E402


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    use_llm: bool = False  # True 时走真实大模型生成（需配置 Key，会产生 token 费用）
    use_semantic: bool = False  # 仅 use_llm=True 时有效：用 bge-small-zh 语义+关键词混合检索


class AgentRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=2000)
    use_llm: bool = False  # True 时使用 OpenAI 兼容工具调用规划器，会产生 token 费用


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def create_app(db_path: Optional[str] = None) -> FastAPI:
    app = FastAPI(
        title="AI 应用练习服务",
        version="0.1.0",
        description="Practice only: grounded RAG (offline TF-IDF/keyword + optional semantic Qdrant + optional LLM) + RulePlanner/optional LLM Agent. Not production.",
    )
    engine = ga.GroundedRAG(alpha=0.5, threshold=0.25, refusal_metric="lexical", top_k=3)
    db_file = str(db_path or (HERE / "history.db"))

    def connect() -> sqlite3.Connection:
        conn = sqlite3.connect(db_file)
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE IF NOT EXISTS request_log ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
            "endpoint TEXT NOT NULL, input TEXT NOT NULL, output TEXT NOT NULL, "
            "elapsed_ms REAL NOT NULL)"
        )
        return conn

    def log_request(endpoint: str, input_text: str, output: dict, elapsed_ms: float) -> None:
        conn = connect()
        try:
            conn.execute(
                "INSERT INTO request_log (created_at, endpoint, input, output, elapsed_ms) "
                "VALUES (?, ?, ?, ?, ?)",
                (_now_iso(), endpoint, input_text,
                 json.dumps(output, ensure_ascii=False), round(elapsed_ms, 3)),
            )
            conn.commit()
        finally:
            conn.close()

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "components": {
                "rag": "offline baseline: keyword + TF-IDF hybrid, lexical gate, citations",
                "rag_llm": "optional via use_llm=true (deepseek-chat); "
                           "add use_semantic=true for bge hybrid; key configured: "
                           + str(bool(llm_rag._env_api_key())),
                "agent": "RulePlanner by default; optional LLMPlanner with use_llm=true",
            },
            "boundary": "practice/demo only; real LLM and semantic Qdrant path are optional; no auth",
        }

    @app.post("/api/rag/ask")
    def rag_ask(req: AskRequest) -> dict:
        t0 = time.perf_counter()
        if req.use_llm:
            try:
                mode = "semantic" if req.use_semantic else "tfidf"
                result = llm_rag.LLMRAG(retrieval_mode=mode).answer(req.question)
            except llm_rag.LLMError as exc:
                raise HTTPException(status_code=503, detail=str(exc))
        else:
            result = engine.answer(req.question)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        log_request("POST /api/rag/ask", req.question, result, elapsed_ms)
        return result

    @app.post("/api/agent/run")
    def agent_run(req: AgentRequest) -> dict:
        t0 = time.perf_counter()
        if req.use_llm:
            try:
                planner = LLMPlanner()
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=503,
                                    detail=f"无法初始化 LLMPlanner：{type(exc).__name__}")
            if not getattr(planner, "api_key", ""):
                raise HTTPException(status_code=503,
                                    detail="未配置 AGENT_LLM_API_KEY，无法启用 LLM Agent")
        else:
            planner = RulePlanner()
        try:
            result = Agent(make_registry(), planner, max_steps=8).run(req.task)
        except RuntimeError as exc:
            # 大模型接口失败/网络错误等；不向调用方暴露任何 Key
            raise HTTPException(status_code=502, detail=f"Agent 运行失败：{exc}")
        payload = {
            "task": result.task,
            "success": result.success,
            "used_llm": bool(req.use_llm),
            "answer": result.answer,
            "steps": result.steps,
            "trace": [
                {"step": s.step, "tool": s.tool, "arguments": s.arguments,
                 "error": s.error, "elapsed_ms": s.elapsed_ms}
                for s in result.trace
            ],
        }
        # LLM 规划器的 token 用量也写进日志，让 /api/metrics 的 total_tokens 包含 Agent 调用
        if req.use_llm and hasattr(planner, "total_usage"):
            payload["usage"] = dict(planner.total_usage)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        log_request("POST /api/agent/run", req.task, payload, elapsed_ms)
        return payload

    @app.get("/api/history")
    def history(limit: int = Query(10, ge=1, le=100)) -> dict:
        conn = connect()
        try:
            rows = conn.execute(
                "SELECT id, created_at, endpoint, input, output, elapsed_ms "
                "FROM request_log ORDER BY id DESC LIMIT ?", (limit,),
            ).fetchall()
            items = []
            for row in rows:
                item = dict(row)
                try:
                    item["output"] = json.loads(item["output"])
                except json.JSONDecodeError:
                    pass
                items.append(item)
            return {"items": items, "count": len(items)}
        finally:
            conn.close()

    @app.get("/api/metrics")
    def metrics() -> dict:
        """返回本地请求日志聚合出的基础指标，便于演示可观测性。"""
        conn = connect()
        try:
            rows = conn.execute(
                "SELECT endpoint, elapsed_ms, output FROM request_log"
            ).fetchall()
        finally:
            conn.close()

        by_endpoint: dict[str, int] = {}
        llm_requests = 0
        refused_requests = 0
        total_tokens = 0
        elapsed_values: list[float] = []
        for row in rows:
            endpoint = str(row["endpoint"])
            by_endpoint[endpoint] = by_endpoint.get(endpoint, 0) + 1
            elapsed_values.append(float(row["elapsed_ms"]))
            try:
                output = json.loads(row["output"])
            except (TypeError, json.JSONDecodeError):
                output = {}
            if isinstance(output, dict):
                if output.get("used_llm") is True:
                    llm_requests += 1
                if output.get("refused") is True:
                    refused_requests += 1
                usage = output.get("usage")
                if isinstance(usage, dict):
                    tokens = usage.get("total_tokens")
                    if isinstance(tokens, (int, float)):
                        total_tokens += int(tokens)

        return {
            "requests": len(rows),
            "by_endpoint": by_endpoint,
            "avg_elapsed_ms": round(sum(elapsed_values) / len(elapsed_values), 3)
            if elapsed_values else 0.0,
            "llm_requests": llm_requests,
            "refused_requests": refused_requests,
            "total_tokens": total_tokens,
        }

    @app.get("/api/questions")
    def sample_questions() -> dict:
        """给演示用：返回练习评测集中的示例问题（不含答案）。"""
        return {"examples": [item["q"] for item in ga.load_questions()]}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
