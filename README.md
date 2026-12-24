# AI 应用开发练习项目集

> 个人练习项目（2026.12） · 非工作经历、非公司项目、非生产系统
> 目标：用可运行、可评测的小项目，系统练习 AI 应用开发的核心链路——**检索增强（RAG）→ 工具调用（Agent）→ 服务化（FastAPI）→ 协议暴露（MCP）**，并保留每一步的真实评测报告与能力边界。

**作者**：武晓鹏 · 哈尔滨华德学院 软件工程 2026 届 · [GitHub](https://github.com/wu2718310004-boop) · 15164695717@163.com

## 项目一览

| 目录 | 做了什么 | 关键技术 | 已验证结果 |
| --- | --- | --- | --- |
| [rag_practice](rag_practice/README.md) | 从关键词基线开始，逐步补齐 TF-IDF 向量、中文语义 Embedding、混合检索、引用/拒答、真实 LLM 生成、Qdrant 本地向量库、PDF/Word/DOCX 文档导入与端到端入库 | Python、numpy、TF-IDF、BAAI/bge-small-zh-v1.5、fastembed + ONNX Runtime、Qdrant（本地模式）、SQLite、DeepSeek API | `pytest` **19 passed**；14 题（12 可答 + 2 无答案）Top1：关键词 10/12 → 语义 11/12 → 混合 12/12；扩展 12 篇文档 / 41 题（35 可答 + 6 无答案）混合 Top1 33/35、Top3 35/35 |
| [agent_practice](agent_practice/README.md) | 最小「规划器 → 工具调用 → 观察 → 再决策」循环，含 JSON Schema 参数校验、工具白名单、超时、最大步数、重复调用保护与 trace | Python、OpenAI `tools/function calling` 格式、DeepSeek API | 8/8 场景任务 + 8/8 工程约束通过；`LLMPlanner` 真实模型调用 1 任务 2 步（1785 tokens） |
| [ai_service](ai_service/README.md) | 把 RAG 与 Agent 封装成 HTTP 服务，落 SQLite 请求日志并聚合延迟、拒答、token 等指标 | FastAPI、uvicorn、SQLite、pytest | `pytest` **14 passed**；`/health`、`/api/rag/ask`、`/api/agent/run`、`/api/history`、`/api/metrics`、`/api/questions` 均已实起验证 |
| [mcp_practice](mcp_practice/README.md) | 按 MCP 协议手写最小 stdio JSON-RPC 服务端，把 Agent 的 4 个工具按协议暴露 | JSON-RPC 2.0、stdio、子进程协议测试 | `pytest` **2 passed**：initialize / tools/list / tools/call / 错误码 |

## 快速开始

```powershell
python -m pip install -r requirements.txt

# 1. RAG 基线与评测（完全离线、零成本）
cd rag_practice
python run_demo.py "展厅几点开放？"
python eval.py
python eval_vector.py
python -m pytest -q

# 2. 语义检索（首次运行会下载 bge-small-zh-v1.5，约 92MB 到 models/）
python eval_semantic.py
python eval_semantic_ext.py

# 3. Agent 工具调用评测
cd ../agent_practice
python eval_agent.py

# 4. FastAPI 服务
cd ../ai_service
python -m pytest -q test_service.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000/docs 可直接试接口

# 5. MCP 最小 stdio 服务
cd ../mcp_practice
python -m pytest -q test_mcp_server.py
```

需要真实大模型生成时，通过环境变量注入 OpenAI 兼容接口（仓库中无任何硬编码密钥）：

```powershell
$env:AGENT_LLM_API_KEY = "你的 Key"
$env:AGENT_LLM_BASE_URL = "https://api.deepseek.com/v1"
$env:AGENT_LLM_MODEL = "deepseek-chat"
```

## 目录结构

```
ai-app-practice/
├── README.md                 本说明
├── requirements.txt          依赖清单
├── .gitignore
├── rag_practice/             关键词 → TF-IDF → 语义 → 混合 → 引用/拒答 → LLM → Qdrant → 文档导入
├── agent_practice/           工具层、循环层、规则/LLM 规划器、8 场景 + 8 工程约束评测
├── ai_service/               FastAPI 服务、SQLite 日志与指标、架构与补齐路线
└── mcp_practice/             最小 stdio JSON-RPC 工具服务端
```

各子目录的 `README.md` 都写了运行命令、真实实测数字与各自的能力边界；评测数据以同目录 `*.json` 报告为准，可重跑复现。

## 事实边界（简历与面试可直接对照）

1. **全部是个人练习项目**，语料为合成/公开文档，不含公司代码、内部数据或真实业务流量；设备状态与动作下发均为本地模拟。
2. 另一个 G1 展厅机器人项目属于独立个人项目，不在本仓库；G1 **未接入向量库**、语音仅为 Edge TTS 播报（无 ASR）。本仓库的 Qdrant / 语义检索 / Agent 是独立练习，不是 G1 的原功能。
3. **Rerank 未做**；语义模型文件约 92MB 未提交到仓库，首次运行需自行下载。
4. 检索评测为小样本合成语料（6 篇 / 12 篇文档），**不代表生产效果**；「无答案题相似度仍然很高」是实测中发现的核心难点，因此拒答策略需要单独设计与评测。
5. MCP 是按协议自行实现的最小版本，**未使用官方 `mcp` Python SDK，未与 Claude Desktop / Cursor 等桌面客户端联调**。
6. `ai_service` 仅监听本地，**无鉴权、无限流、无并发压测、无生产监控**；请求日志为本地 SQLite 文件。
7. 真实 LLM 调用需自备 API Key 并消耗 token；所有离线评测与单测默认不调用外部模型。
