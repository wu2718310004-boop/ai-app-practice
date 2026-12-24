# -*- coding: utf-8 -*-
"""Agent 工具层：工具注册、JSON Schema 校验、白名单、超时保护、实际执行。

面试可讲要点：
- 模型只负责"决定调用哪个工具、传什么参数"，真正执行在工具层；
- 执行前必须校验：工具是否存在、是否在白名单、参数类型/必填/枚举；
- 工具抛错或超时，不能把 Agent 循环打崩，要转成 observation 让规划器处理；
- 本项目为练习项目：设备状态与动作下发都是本地模拟，不连接真实机器人。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import sys
import pathlib

_RAG_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "rag_practice")
if _RAG_DIR not in sys.path:
    sys.path.insert(0, _RAG_DIR)
import grounded_answer  # noqa: E402

# 练习用模拟动作白名单（不是真实 G1 SDK 指令集）
ACTIONS = ["站立", "坐下", "前进", "后退", "左转", "右转", "挥手", "急停"]


class ToolError(Exception):
    """可预期的工具调用失败（参数错误、白名单、超时、执行异常）。"""


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[["ToolRegistry", dict], Any]
    timeout_s: float = 2.0


class ToolRegistry:
    def __init__(self, allowlist: Optional[List[str]] = None,
                 device: Optional[dict] = None):
        self._tools: Dict[str, ToolSpec] = {}
        self.allowlist = set(allowlist) if allowlist is not None else None
        self.device = {"connected": True, "battery": 86, "last_action": None}
        if device:
            self.device.update(device)

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def names(self) -> List[str]:
        return list(self._tools)

    def schemas(self) -> List[dict]:
        return [{"name": s.name, "description": s.description,
                 "parameters": s.parameters} for s in self._tools.values()]

    def _validate(self, name: str, args: Any) -> None:
        if name not in self._tools:
            raise ToolError(f"未知工具: {name}")
        if self.allowlist is not None and name not in self.allowlist:
            raise ToolError(f"工具 {name} 不在白名单内")
        if not isinstance(args, dict):
            raise ToolError("参数校验失败: arguments 必须是 JSON 对象")
        schema = self._tools[name].parameters
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for k in args:
                if k not in props:
                    raise ToolError(f"参数校验失败: 未知参数 {k}")
        for k in schema.get("required", []):
            if k not in args:
                raise ToolError(f"参数校验失败: 缺少必填参数 {k}")
        for k, v in args.items():
            rule = props.get(k, {})
            expected = rule.get("type")
            if expected == "string" and not isinstance(v, str):
                raise ToolError(f"参数校验失败: {k} 应为 string")
            if expected == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
                raise ToolError(f"参数校验失败: {k} 应为 integer")
            if expected == "boolean" and not isinstance(v, bool):
                raise ToolError(f"参数校验失败: {k} 应为 boolean")
            if expected == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
                raise ToolError(f"参数校验失败: {k} 应为 number")
            enum = rule.get("enum")
            if enum is not None and v not in enum:
                raise ToolError(
                    f"参数校验失败: {k} 必须在允许列表内，收到 {v!r}，允许: {enum}")

    def call(self, name: str, args: dict, timeout_s: Optional[float] = None) -> Any:
        self._validate(name, args)
        spec = self._tools[name]
        timeout = spec.timeout_s if timeout_s is None else timeout_s
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(spec.handler, self, args)
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError:
            future.cancel()
            raise ToolError(f"工具 {name} 执行超时（超过 {timeout}s）")
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - 工具异常统一转成可处理错误
            raise ToolError(f"工具 {name} 执行异常: {exc}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)


# ---------------- 工具实现 ----------------

_ENGINE = None


def _get_engine():
    """复用 rag_practice 的带引用/拒答问答引擎（词面门槛 0.25 + 混合排序）。"""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = grounded_answer.GroundedRAG(
            alpha=0.5, threshold=0.25, refusal_metric="lexical", top_k=3)
    return _ENGINE


def _search_kb(registry: ToolRegistry, args: dict) -> dict:
    query = args["query"].strip()
    if not query:
        raise ToolError("query 不能为空")
    refused, hits = _get_engine().retrieve(query)
    if refused:
        return {"found": False, "results": []}
    results = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title,
                "text": c.text, "score": round(float(s), 3)} for s, c in hits]
    return {"found": True, "results": results}


def _get_device_status(registry: ToolRegistry, args: dict) -> dict:
    return dict(registry.device)


def _get_robot_actions(registry: ToolRegistry, args: dict) -> dict:
    return {"actions": list(ACTIONS)}


def _send_robot_command(registry: ToolRegistry, args: dict) -> dict:
    action = args["action"]
    if not registry.device.get("connected"):
        raise ToolError("设备未连接，无法下发动作")
    registry.device["last_action"] = action
    return {"ok": True, "action": action, "connected": True}


def make_registry(device: Optional[dict] = None,
                  allowlist: Optional[List[str]] = None) -> ToolRegistry:
    reg = ToolRegistry(allowlist=allowlist, device=device)
    reg.register(ToolSpec(
        name="search_kb", description="在展厅知识库中检索与问题相关的资料片段（带引用，找不到会返回 found=false）。",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_search_kb,
    ))
    reg.register(ToolSpec(
        name="get_device_status", description="查询机器人设备当前连接状态、电量与上次执行动作（本地模拟）。",
        parameters={"type": "object", "properties": {}, "required": [],
                    "additionalProperties": False},
        handler=_get_device_status,
    ))
    reg.register(ToolSpec(
        name="get_robot_actions", description="查询机器人允许执行的动作列表（本地模拟）。",
        parameters={"type": "object", "properties": {}, "required": [],
                    "additionalProperties": False},
        handler=_get_robot_actions,
    ))
    reg.register(ToolSpec(
        name="send_robot_command", description="下发一个机器人动作（本地模拟，动作必须在允许列表内且设备已连接）。",
        parameters={
            "type": "object",
            "properties": {"action": {"type": "string", "enum": list(ACTIONS)}},
            "required": ["action"],
            "additionalProperties": False,
        },
        handler=_send_robot_command,
    ))
    return reg
