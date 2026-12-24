# -*- coding: utf-8 -*-
"""最小 Agent 工具调用循环：Plan -> Tool Call -> Observation -> ... -> Final。

约束（面试可讲）：
- max_steps：最多执行多少轮工具调用，防止无限循环；
- step_timeout_s：单次工具调用超时，超时转为错误 observation，不让循环卡死；
- 重复调用保护：连续两次相同的 tool + arguments 直接终止，避免死循环；
- trace：记录每步工具、参数、观察结果、错误与耗时，便于调试与评测。
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from tools import ToolError, ToolRegistry


@dataclass
class Step:
    step: int
    tool: str
    arguments: dict
    observation: Any
    error: Optional[str]
    elapsed_ms: float


@dataclass
class AgentResult:
    task: str
    success: bool
    answer: str
    steps: int
    trace: List[Step] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class Agent:
    def __init__(self, registry: ToolRegistry, planner, max_steps: int = 8,
                 step_timeout_s: float = 2.0):
        self.registry = registry
        self.planner = planner
        self.max_steps = max_steps
        self.step_timeout_s = step_timeout_s

    def run(self, task: str) -> AgentResult:
        t_start = time.perf_counter()
        history: List[Dict[str, Any]] = []
        trace: List[Step] = []

        while len(trace) < self.max_steps:
            decision = self.planner.next_action(task, history, self.registry.schemas())
            if not isinstance(decision, dict):
                raise ValueError("planner.next_action 必须返回 dict")
            if "final" in decision:
                return AgentResult(task=task, success=True,
                                   answer=str(decision["final"]),
                                   steps=len(trace), trace=trace,
                                   elapsed_ms=round((time.perf_counter() - t_start) * 1000, 3))
            if "tool" not in decision:
                raise ValueError("decision 必须包含 tool 或 final")
            tool = decision["tool"]
            arguments = decision.get("arguments") or {}

            # 重复调用保护：连续两次相同的 tool + arguments 直接终止
            if trace and trace[-1].tool == tool and trace[-1].arguments == arguments:
                return AgentResult(task=task, success=False,
                                   answer="检测到重复调用同一工具与参数，提前终止。",
                                   steps=len(trace), trace=trace,
                                   elapsed_ms=round((time.perf_counter() - t_start) * 1000, 3))

            t0 = time.perf_counter()
            try:
                observation = self.registry.call(tool, arguments, timeout_s=self.step_timeout_s)
                error = None
            except ToolError as exc:
                observation = {"error": str(exc)}
                error = str(exc)
            elapsed = round((time.perf_counter() - t0) * 1000, 3)
            trace.append(Step(step=len(trace) + 1, tool=tool, arguments=arguments,
                              observation=observation, error=error, elapsed_ms=elapsed))
            history.append({"role": "tool", "name": tool, "arguments": arguments, "content": observation})

        return AgentResult(task=task, success=False,
                           answer=f"达到最大步数上限（{self.max_steps}），任务未完成。",
                           steps=len(trace), trace=trace,
                           elapsed_ms=round((time.perf_counter() - t_start) * 1000, 3))
