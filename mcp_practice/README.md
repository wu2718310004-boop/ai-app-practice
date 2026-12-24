# MCP 协议练习（最小 stdio JSON-RPC 服务）

> 个人练习项目 · 2026-12-21 · 本地可运行
> 目的：理解并跑通 MCP 的核心交互：`initialize` → `notifications/initialized` → `tools/list` → `tools/call`，把已有 Agent 工具按协议暴露。

## 实现内容
- `server.py`：按 MCP stdio（JSON-RPC 2.0，按行分隔）写的最小服务端，**未使用官方 `mcp` Python SDK**（官方包依赖多/未安装）。
- 复用 `../agent_practice` 的工具注册表（4 个工具）：
  - `search_kb`（知识库检索：关键词+TF-IDF 基线）
  - `get_device_status`（设备状态模拟）
  - `get_robot_actions`（动作白名单）
  - `send_robot_command`（动作下发模拟）
- 支持方法：`initialize`、`notifications/initialized`（不回复）、`ping`、`tools/list`、`tools/call`。
- 错误：未知方法 -32601、JSON 解析错误 -32700、工具执行错误按 MCP 放进 `result.isError=true` 的 content 里。

## 怎么跑
```powershell
cd mcp_practice
python -m pytest -q test_mcp_server.py     # 2 passed（子进程协议测试）
```
也可以手动做一行行 JSON-RPC（每行一个 JSON，stdout 每行一个响应）：
```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"demo","version":"0.1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_kb","arguments":{"query":"展厅几点开放？"}}}
```

## 已实测（2026-12-21）
- `test_mcp_server.py`：**2 passed**
  - `initialize` 返回 protocolVersion / capabilities.tools / serverInfo；
  - notification 不回复；`tools/list` 返回 4 个工具和 inputSchema；
  - `tools/call search_kb` 返回 `isError=false`，text 含 “found” 和 “9点”；
  - `tools/call send_robot_command("后空翻")` 返回 `isError=true` 且含参数校验信息；
  - 未知方法 -32601、坏 JSON -32700、ping 正常。

## 边界（必须如实讲，不能吹）
1. **未使用官方 MCP SDK**，是按 JSON-RPC/MCP 协议自己写的最小实现；协议版本按客户端传回。
2. **没有与 Claude Desktop / Cursor 等真实 MCP 客户端联调**；只做了自己的子进程协议测试。
3. 工具与 `agent_practice` 相同：设备状态/动作是本地模拟；`search_kb` 是关键词+TF-IDF，不接真实 Qdrant 或 LLM。
4. 无鉴权、无 TLS/HTTP 传输、无多客户端并发、无生产监控。
5. 面试可讲：“我按 MCP 协议写过最小 stdio 工具服务，理解 initialize/tools/list/tools/call 和错误边界；未用官方 SDK 和桌面客户端实测，MCP 是理解而非生产经验。”

## 后续可选
- 用官方 mcp SDK 或接入真实 MCP 客户端验证互操作性；
- 把工具换成 Qdrant + LLM 版；加更多工具 Schema；记录调用日志。
