# -*- coding: utf-8 -*-
"""MCP stdio 服务测试：用子进程按 JSON-RPC 行协议收发。"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER = HERE / "server.py"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}


def start():
    return subprocess.Popen(
        [sys.executable, str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1, cwd=str(HERE), env=ENV,
    )


def send(p, obj):
    p.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
    p.stdin.flush()


def recv(p):
    line = p.stdout.readline()
    assert line, "服务端没有输出"
    return json.loads(line)


def test_mcp_handshake_list_and_call():
    p = start()
    try:
        send(p, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                 "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                            "clientInfo": {"name": "pytest", "version": "0.1"}}})
        r = recv(p)
        assert r["jsonrpc"] == "2.0" and r["id"] == 1
        assert r["result"]["protocolVersion"] == "2025-03-26"
        assert "tools" in r["result"]["capabilities"]
        assert r["result"]["serverInfo"]["name"] == "g1-practice-tools"

        # notification 不应有响应；随后 tools/list 的响应应为 id=2
        send(p, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        send(p, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        r = recv(p)
        assert r["id"] == 2
        tools = r["result"]["tools"]
        names = {t["name"] for t in tools}
        assert names == {"search_kb", "get_device_status", "get_robot_actions", "send_robot_command"}
        assert all(t["inputSchema"]["type"] == "object" for t in tools)

        send(p, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                 "params": {"name": "search_kb", "arguments": {"query": "展厅几点开放？"}}})
        r = recv(p)
        assert r["id"] == 3 and r["result"]["isError"] is False
        text = r["result"]["content"][0]["text"]
        assert "found" in text and "9点" in text

        send(p, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                 "params": {"name": "send_robot_command", "arguments": {"action": "后空翻"}}})
        r = recv(p)
        assert r["id"] == 4 and r["result"]["isError"] is True
        assert "后空翻" in r["result"]["content"][0]["text"]
    finally:
        p.terminate()
        p.wait(timeout=5)


def test_mcp_protocol_errors_and_ping():
    p = start()
    try:
        send(p, {"jsonrpc": "2.0", "id": 1, "method": "no/such_method", "params": {}})
        r = recv(p)
        assert r["id"] == 1 and r["error"]["code"] == -32601

        p.stdin.write("{not valid json\n")
        p.stdin.flush()
        r = recv(p)
        assert r["id"] is None and r["error"]["code"] == -32700

        send(p, {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
        r = recv(p)
        assert r["id"] == 2 and r["result"] == {}
    finally:
        p.terminate()
        p.wait(timeout=5)
