# -*- coding: utf-8 -*-
"""命令行演示：
  python run_agent.py "让机器人挥手"            # 离线规则规划器（默认，不调模型）
  python run_agent.py --llm "让机器人挥手"      # 真实 LLM 规划器（需配置环境变量）
"""
import json
import sys

from agent import Agent
from planners import LLMPlanner, RulePlanner
from tools import make_registry


def main():
    args = sys.argv[1:]
    use_llm = False
    if args and args[0] == "--llm":
        use_llm = True
        args = args[1:]
    task = " ".join(args).strip() or "让机器人挥手"
    planner = LLMPlanner() if use_llm else RulePlanner()
    label = "LLMPlanner（真实大模型）" if use_llm else "RulePlanner（离线规则）"
    print(f"规划器: {label}")
    print("任务:", task)
    try:
        result = Agent(make_registry(), planner, max_steps=8).run(task)
    except RuntimeError as exc:
        print("运行失败:", exc)
        return
    if use_llm:
        # 大模型可能在多步内调用工具，打印完整回答与调用轨迹
        pass
    print("回答:", result.answer)
    print(f"循环完成={result.success} | 工具调用步数={result.steps} | 总耗时={result.elapsed_ms}ms")
    if use_llm:
        print("本次模型 token 用量:", planner.total_usage)
    for s in result.trace:
        obs = json.dumps(s.observation, ensure_ascii=False)
        if len(obs) > 100:
            obs = obs[:100] + "..."
        print(f"  step{s.step} {s.tool}({json.dumps(s.arguments, ensure_ascii=False)}) -> {obs}"
              + (f" [error] {s.error}" if s.error else ""))


if __name__ == "__main__":
    main()
