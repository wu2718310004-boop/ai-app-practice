# AI 应用练习服务（FastAPI）

> 个人练习项目 · 2026-12-20 · 本地可运行
> 把已实现的 grounded RAG 问答与 Agent 工具调用练习，封装成 HTTP 服务，并落 SQLite 请求日志。
> 目的：补齐 AI 应用开发岗位的“**接口开发 + 服务化 + 持久化 + 自动化测试**”证据。

## 结构
```
ai_service/
  app.py            FastAPI 应用：/health、/api/rag/ask、/api/agent/run、/api/history、/api/metrics、/api/questions
  test_service.py   13 个 pytest 用例（TestClient）
  README.md         本说明
```
依赖见仓库根目录 `requirements.txt`（`fastapi`、`uvicorn`、`httpx`、`pytest`、`numpy` 等），并复用同级 `../rag_practice`、`../agent_practice`。

## 怎么跑
```powershell
cd ai_service
python -m pytest -q test_service.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
启动后浏览器打开 `http://127.0.0.1:8000/docs` 可直接点接口试；或 PowerShell：
```powershell
$body = '{"question":"展厅几点开放？"}'
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/rag/ask" -Method Post -ContentType "application/json" -Body $body
```
> PowerShell 5 发送中文可能乱码；最稳妥是在 /docs 页面里输入中文，或用 Python httpx。

## 接口
| 方法 | 路径 | 功能 |
|---|---|---|
| GET | `/health` | 健康检查（返回组件与边界声明；含 llm key 是否已配置布尔值） |
| POST | `/api/rag/ask` | 输入 `{"question":"...", "use_llm": false, "use_semantic": false}`（默认离线零成本；`use_llm=true` 走真实大模型生成，需 Key，会花 token；再设 `use_semantic=true` 用 bge-small-zh 语义+关键词混合检索） |
| POST | /api/agent/run | 输入 `{"task":"...", "use_llm": false}`。默认 RulePlanner（离线零成本）；`use_llm=true` 使用 OpenAI 兼容的 LLMPlanner（需通过环境变量配置 Key、消耗 token；缺 Key 返回 503、模型失败返回 502）。返回 answer、steps、success、trace[] |
| GET | `/api/history?limit=10` | 查看最近请求日志（SQLite `history.db`） |
| GET | `/api/metrics` | 从本地请求日志聚合请求数、平均延迟、LLM 调用数、拒答数和 token 数（含 Agent 走 LLM 的 usage） |
| GET | `/api/questions` | 返回评测集问题示例 |

## 已验证（2026-12-20）
- `pytest -q test_service.py`：**14 passed**（含 `use_llm`、`use_semantic` 路由的 mock 测试、Agent 可选 LLM 路由错误处理、SQLite 日志聚合指标测试、Agent LLM token 计入指标测试；默认离线路径不花钱）。
- 实起 uvicorn 实测：
  - `POST /api/rag/ask` “展厅几点开放？” → HTTP 200，`refused=false`，2 条 citations，回答包含“9点”。
  - `POST /api/agent/run` “先查一下展厅开放时间，再让机器人左转” → HTTP 200，`steps=3`，工具顺序 `search_kb → get_device_status → send_robot_command`，回答含“左转”。
  - `GET /api/history` 测试验证可写入并读回（见 `test_history_persists`）。

## 边界（简历/面试必须如实讲）
1. **不是生产服务**：无登录鉴权、无权限隔离、无并发压测、无限流/监控；只监听本地。
2. **RAG 仍是练习版**：默认接口是关键词 + TF-IDF 基线。可选语义模式使用 bge-small-zh、关键词混合检索和 Qdrant 本地模式。语料规模和评测集有限，未做 Rerank 或生产级压测。
3. **Agent 规划器**：HTTP 服务默认使用 RulePlanner。独立的 LLMPlanner 已用模型完成一次真实工具调用验证，本服务保留 use_llm 作为显式开关。
4. 知识库为合成练习语料，非公司数据；Agent 的设备/动作是本地模拟。
5. 请求日志是 SQLite 本地文件；`history.db` 包括输入输出，仅演示。

## 目标框架与补齐路线
见 [架构与补齐路线](架构与补齐路线.md)（六层框架图、当前 vs 2026 缺口、四步补齐顺序）。

## 下一步（优先级）
- 更大评测集和 badcase 回归（当前仅 14 题/6 篇合成文档，小样本），比较 TF-IDF、bge 语义与 Qdrant 路径的拒答/延迟。
- 文档导入（PDF/Word）与切片、权限/审计、多轮历史。
- Rerank 与更完整的线上监控；当前只做本地日志聚合的基础指标，未做 Rerank。
- 已脱敏后公开；简历中只能标注“个人练习项目”。
