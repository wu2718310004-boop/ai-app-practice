# -*- coding: utf-8 -*-
"""MCP 协议最小 stdio 服务（练习项目，非官方 SDK 实现）。

实现的 JSON-RPC 2.0 方法：
- initialize：返回 protocolVersion / capabilities(tools) / serverInfo
- notifications/initialized：通知，不回复
- ping：返回 {}
- tools/list：返回 4 个工具（名字/描述/JSON Schema inputSchema）
- tools/call：调用我们的工具注册表（search_kb/get_device_status/get_robot_actions/send_robot_command）
- 未知方法：-32601；非法参数：-32602；JSON 解析错误：-32700

边界（简历/面试必须如实）：
- 这是按 MCP stdio/JSON-RPC 协议写的最小练习实现，没有使用官方 mcp Python SDK；
- 没有与 Claude Desktop/Cursor 等真实 MCP 客户端联调过；
- 工具行为同 agent_practice：设备/动作都是本地模拟，检索是关键词+TF-IDF 基线。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parent
for _d in ("agent_practice", "rag_practice"):
    _p = str(PROJECTS / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools import ToolError, make_registry  # noqa: E402

SERVER_NAME = "g1-practice-tools"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL = "2025-03-26"


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def tool_list(registry) -> list:
    return [{"name": s["name"], "description": s["description"],
             "inputSchema": s["parameters"]} for s in registry.schemas()]


def dispatch(registry, method: str, params: dict) -> dict:
    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion") or DEFAULT_PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": tool_list(registry)}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or not name:
            raise RpcError(-32602, "tools/call 缺少 name")
        if not isinstance(arguments, dict):
            raise RpcError(-32602, "tools/call 的 arguments 必须是对象")
        try:
            value = registry.call(name, arguments)
            text = json.dumps(value, ensure_ascii=False)
            return {"content": [{"type": "text", "text": text}], "isError": False}
        except ToolError as exc:
            # MCP: 工具执行错误放在 result.isError，而不是 JSON-RPC error
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    raise RpcError(-32601, f"Method not found: {method}")


def serve() -> int:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    registry = make_registry()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        msg_id = None
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("请求必须是对象")
            msg_id = msg.get("id")
            if msg_id is None:
                # notification（例如 notifications/initialized）不回复
                continue
            method = msg.get("method")
            params = msg.get("params") or {}
            if not isinstance(method, str) or not isinstance(params, dict):
                raise RpcError(-32600, "Invalid Request")
            try:
                result = dispatch(registry, method, params)
                response = {"jsonrpc": "2.0", "id": msg_id, "result": result}
            except RpcError as exc:
                response = {"jsonrpc": "2.0", "id": msg_id,
                            "error": {"code": exc.code, "message": exc.message}}
        except json.JSONDecodeError as exc:
            response = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"}}
        except Exception as exc:  # noqa: BLE001 - 保证服务不因坏输入退出
            response = {"jsonrpc": "2.0", "id": msg_id,
                        "error": {"code": -32603, "message": f"Internal error: {exc}"}}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
