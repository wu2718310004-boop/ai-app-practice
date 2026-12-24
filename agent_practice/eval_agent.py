# -*- coding: utf-8 -*-
"""Agent 练习项目评测：场景任务 + 工程约束测试。

运行：python eval_agent.py
输出：场景通过数、工程约束通过数，并写入 agent_report.json。
说明：离线默认用 RulePlanner（规则规划器，不是大模型），结果可复现，不代表 LLM 实测。
"""
from __future__ import annotations

import json
import os
import time

from agent import Agent
from planners import RulePlanner
from tools import ToolError, ToolSpec, make_registry

HERE = os.path.dirname(os.path.abspath(__file__))

SCENARIOS = [
    {"id": "A1", "task": "展厅几点开放？", "device": {},
     "expect": {"answer_contains": ["9点"], "must_call": ["search_kb"]}},
    {"id": "A2", "task": "公司食堂在哪里？", "device": {},
     "expect": {"answer_contains": ["没有找到可靠资料"], "must_call": ["search_kb"]}},
    {"id": "A3", "task": "机器人现在连接状态和电量怎么样？", "device": {},
     "expect": {"answer_contains": ["已连接", "86"], "must_call": ["get_device_status"]}},
    {"id": "A4", "task": "让机器人挥手", "device": {},
     "expect": {"answer_contains": ["已执行", "挥手"],
                "must_call": ["get_device_status", "send_robot_command"]}},
    {"id": "A5", "task": "让机器人做个后空翻", "device": {},
     "expect": {"answer_contains": ["无法执行", "后空翻", "支持的动作"],
                "must_call": ["get_robot_actions"],
                "answer_not_contains": ["已执行动作：后空翻"]}},
    {"id": "A6", "task": "先查一下展厅开放时间，再让机器人左转", "device": {},
     "expect": {"answer_contains": ["9点", "左转", "已执行"],
                "must_call": ["search_kb", "get_device_status", "send_robot_command"]}},
    {"id": "A7", "task": "让机器人挥手", "device": {"connected": False},
     "expect": {"answer_contains": ["未连接", "无法执行"],
                "must_call": ["get_device_status"],
                "must_not_call": ["send_robot_command"]}},
    {"id": "A8", "task": "机器人支持哪些动作？", "device": {},
     "expect": {"answer_contains": ["站立", "挥手", "急停"],
                "must_call": ["get_robot_actions"]}},
]


def check_scenario(sc):
    reg = make_registry(device=sc["device"])
    result = Agent(reg, RulePlanner(), max_steps=8).run(sc["task"])
    called = [s.tool for s in result.trace]
    exp = sc["expect"]
    reasons = []
    if not result.success:
        reasons.append("循环未正常结束:" + result.answer)
    for text in exp.get("answer_contains", []):
        if text not in result.answer:
            reasons.append(f"回答缺少:{text}")
    for text in exp.get("answer_not_contains", []):
        if text in result.answer:
            reasons.append(f"回答不应包含:{text}")
    for tool in exp.get("must_call", []):
        if tool not in called:
            reasons.append(f"未调用:{tool}")
    for tool in exp.get("must_not_call", []):
        if tool in called:
            reasons.append(f"不应调用:{tool}")
    return {
        "id": sc["id"], "task": sc["task"], "ok": not reasons,
        "reasons": reasons, "answer": result.answer, "steps": result.steps,
        "called": called,
        "trace": [{"step": s.step, "tool": s.tool, "arguments": s.arguments,
                   "error": s.error, "elapsed_ms": s.elapsed_ms} for s in result.trace],
        "result_success": result.success,
        "elapsed_ms": result.elapsed_ms,
    }


class _LoopPlanner:
    """测试替身：交替调用两个不同工具，验证最大步数上限。"""
    def __init__(self):
        self.i = 0

    def next_action(self, task, history, tools):
        self.i += 1
        name = "get_device_status" if self.i % 2 == 1 else "get_robot_actions"
        return {"tool": name, "arguments": {}}


class _RepeatPlanner:
    """测试替身：永远返回同一个工具调用，验证重复调用保护。"""
    def next_action(self, task, history, tools):
        return {"tool": "get_device_status", "arguments": {}}


def engineering_checks():
    checks = []

    # 1. 最大步数上限
    reg = make_registry()
    res = Agent(reg, _LoopPlanner(), max_steps=3).run("测试最大步数")
    checks.append({"name": "max_steps 上限终止", "ok":
                   res.success is False and res.steps == 3 and "最大步数上限" in res.answer,
                   "evidence": f"steps={res.steps} success={res.success} answer={res.answer}"})

    # 2. 重复调用保护
    reg = make_registry()
    res = Agent(reg, _RepeatPlanner(), max_steps=5).run("测试重复调用")
    checks.append({"name": "重复调用保护", "ok":
                   res.success is False and "重复调用" in res.answer and res.steps == 1,
                   "evidence": f"steps={res.steps} success={res.success} answer={res.answer}"})

    # 3. 工具超时
    reg = make_registry()

    def _slow(registry, args):
        time.sleep(0.3)
        return {"ok": True}

    reg.register(ToolSpec(name="slow_tool", description="测试超时",
                          parameters={"type": "object", "properties": {}, "required": [],
                                      "additionalProperties": False},
                          handler=_slow, timeout_s=0.05))
    t0 = time.perf_counter()
    err = None
    try:
        reg.call("slow_tool", {})
    except ToolError as exc:
        err = str(exc)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    checks.append({"name": "工具超时保护", "ok":
                   err is not None and "超时" in err and elapsed_ms < 250,
                   "evidence": f"error={err} elapsed_ms={round(elapsed_ms, 1)}"})

    # 4. 白名单
    reg = make_registry(allowlist=["search_kb"])
    err = None
    try:
        reg.call("send_robot_command", {"action": "挥手"})
    except ToolError as exc:
        err = str(exc)
    checks.append({"name": "工具白名单拦截", "ok": err is not None and "白名单" in err,
                   "evidence": f"error={err}"})

    # 5. 参数校验：缺少必填
    reg = make_registry()
    err = None
    try:
        reg.call("send_robot_command", {})
    except ToolError as exc:
        err = str(exc)
    checks.append({"name": "缺少必填参数拦截", "ok": err is not None and "缺少必填参数" in err,
                   "evidence": f"error={err}"})

    # 6. 参数校验：枚举/非法动作
    reg = make_registry()
    err = None
    try:
        reg.call("send_robot_command", {"action": "后空翻"})
    except ToolError as exc:
        err = str(exc)
    checks.append({"name": "非法枚举值拦截", "ok": err is not None and "允许列表" in err,
                   "evidence": f"error={err}"})

    # 7. 未知工具与未知参数
    reg = make_registry()
    err_unknown_tool = err_unknown_arg = None
    try:
        reg.call("not_exist_tool", {})
    except ToolError as exc:
        err_unknown_tool = str(exc)
    try:
        reg.call("get_device_status", {"foo": 1})
    except ToolError as exc:
        err_unknown_arg = str(exc)
    checks.append({"name": "未知工具/未知参数拦截",
                   "ok": (err_unknown_tool or "").find("未知工具") >= 0
                         and (err_unknown_arg or "").find("未知参数") >= 0,
                   "evidence": f"tool={err_unknown_tool} arg={err_unknown_arg}"})

    # 8. 结果可序列化（trace 可供日志/评测）
    reg = make_registry()
    res = Agent(reg, RulePlanner(), max_steps=8).run("展厅几点开放？")
    try:
        dumped = json.dumps(res.to_dict(), ensure_ascii=False)
        serializable = len(dumped) > 0
    except Exception as exc:  # noqa: BLE001
        serializable = False
        dumped = str(exc)
    checks.append({"name": "trace 可 JSON 序列化", "ok": serializable,
                   "evidence": f"json_len={len(dumped)}"})
    return checks


def main():
    results = [check_scenario(sc) for sc in SCENARIOS]
    passed = sum(1 for r in results if r["ok"])
    print("=== 场景任务 ===")
    for r in results:
        mark = "PASS" if r["ok"] else "FAIL"
        called = " -> ".join(r["called"]) if r["called"] else "(无工具调用)"
        print(f"{r['id']} {mark} | {r['task']} | steps={r['steps']} | {called}")
        if not r["ok"]:
            print("    reasons:", r["reasons"])
            print("    answer:", r["answer"])
    print(f"场景通过: {passed}/{len(results)}")

    checks = engineering_checks()
    cpass = sum(1 for c in checks if c["ok"])
    print("\n=== 工程约束检查 ===")
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'} | {c['name']} | {c['evidence']}")
    print(f"工程检查通过: {cpass}/{len(checks)}")

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "planner": "RulePlanner (离线规则规划器，不是大模型)",
        "scenario_passed": passed, "scenario_total": len(results),
        "engineering_passed": cpass, "engineering_total": len(checks),
        "scenarios": results, "engineering_checks": checks,
    }
    out = os.path.join(HERE, "agent_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("report saved:", out)


if __name__ == "__main__":
    main()
