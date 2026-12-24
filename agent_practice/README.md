# Agent 工具调用练习项目（个人练习，2026-12-20）

> 目的：补齐 2026 AI 应用开发岗高频考点——**Agent / 工具调用（Function Calling）/ 工程约束 / 评测**。
> 性质：**个人练习项目**，本地可运行；不是工作经历，不是 G1 原项目功能。

## 它是什么（一句话）
一个最小的"规划器 → 工具调用 → 观察结果 → 再决策"循环：
- 工具层：4 个工具 + JSON Schema 校验 + 白名单 + 超时 + 异常转 observation；
- 循环层：最大步数、重复调用保护、trace 记录；
- 规划器：`RulePlanner`（离线规则，确定性评测用）/ `LLMPlanner`（OpenAI 兼容接口，需 API Key，已用 deepseek-chat 实测 1 任务 2 步）。

## 目录
```
agent_practice/
  README.md        本说明
  tools.py         工具注册表、参数校验、白名单、超时、4 个工具实现
  agent.py         Agent 循环（max_steps / 超时 / 重复调用保护 / trace）
   planners.py      RulePlanner（规则） + LLMPlanner（真实 LLM 接口）
  eval_agent.py    8 个场景任务 + 8 项工程约束测试
  run_agent.py     命令行演示
  agent_report.json 真实运行生成的报告
```

## 4 个工具（本地模拟）
| 工具 | 作用 | 关键点 |
|---|---|---|
| `search_kb` | 调 `../rag_practice` 的带引用/拒答 RAG 检索 | 找不到返回 `found=false` |
| `get_device_status` | 查连接状态、电量、上次动作 | 本地模拟 |
| `get_robot_actions` | 查允许动作列表 | 8 个模拟动作 |
| `send_robot_command` | 下发动作 | 枚举校验 + 未连接报错 |

## 怎么跑
```
cd agent_practice
python eval_agent.py                  # 8 场景 + 8 工程检查 + 生成 agent_report.json
python run_agent.py "让机器人挥手"      # 单条演示
python run_agent.py "先查一下展厅开放时间，再让机器人左转"
python run_agent.py "让机器人做个后空翻" # 非法动作走校验与兜底

# 真实 LLM 规划器（通过环境变量配置 Key；不要把 Key 写进代码/公开仓库）
python run_agent.py --llm "让机器人挥手"
```
环境变量（PowerShell 示例，Key 换成自己的，不要发聊天）：
```powershell
$env:AGENT_LLM_API_KEY="你的Key"
$env:AGENT_LLM_BASE_URL="https://api.deepseek.com/v1"   # 若用其他 OpenAI 兼容服务则改这里
$env:AGENT_LLM_MODEL="deepseek-chat"                     # 按服务商模型名改
```
也支持直接用环境变量 `DEEPSEEK_API_KEY`。若未配置 Key，`--llm` 会报“未配置 AGENT_LLM_API_KEY，无法调用 LLMPlanner”。

## 真实结果（2026-12-20 实跑）
- 场景任务 **8/8 通过**：
  - 知识问答带引用（A1）、无答案拒答（A2）
  - 状态查询（A3）、动作下发（A4）
  - 非法动作：先被枚举校验拦下，再查动作列表给出说明（A5，3 步）
  - 多步任务：检索 + 状态 + 动作（A6，3 步）
  - 设备未连接：不调用下发工具，直接说明（A7）
  - 动作列表查询（A8）
- 工程检查 **8/8 通过**：最大步数终止、重复调用保护、工具超时（0.05s 超时立即返回）、白名单、缺参、非法枚举、未知工具/参数、trace JSON 序列化。
- 数据以 `agent_report.json` 为准（每次可重跑复现）。

## 必须说清的边界（面试/简历都不能越过）
1. `RulePlanner` 是**规则规划器，不是大模型**。离线评测验证的是循环、校验、工具层、兜底逻辑。
2. `LLMPlanner` 已按 OpenAI `tools/function calling` 格式实现，并用 `deepseek-chat` 实测 1 个任务（2 步：`get_device_status → send_robot_command("挥手")`，prompt 1689 + completion 96 = 1785 tokens）；仅单次验证，未批量评测。
3. 设备状态、动作下发、动作列表都是**本地模拟**，不连接真实机器人或 SDK。
4. 这是练习项目，**不能写进工作经历**；简历中应标注为「个人练习项目」。

## 如果你想亲手改（面试前必做）
1. 在 `ACTIONS` 里加一个动作（如"跳舞"），重跑 eval，看 A8 文案变化。
2. 把 `Agent(..., max_steps=8)` 改成 2，跑 A6（需要 3 步），看它如何报最大步数。
3. 改 `LLMPlanner` 里系统提示，配自己的 Key 跑一条（可选）。
4. 手画一张图：用户任务 → Planner → ToolRegistry.validate → 执行/异常 → Observation → 回到 Planner → Final。
