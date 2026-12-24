# -*- coding: utf-8 -*-
"""规划器：决定"下一步调用哪个工具/传什么参数"或"给出最终回答"。

两种实现（接口一致：next_action(task, history, tool_schemas) -> dict）：
1. RulePlanner：离线规则规划器，不调用任何模型；用于确定性测试 Agent 循环。
   —— 它是离线规则规划器，不代表"大模型在做规划"。
2. LLMPlanner：OpenAI 兼容 Chat Completions + tools(function calling) 的真实模型规划。
   —— 需要环境变量提供 API 地址/Key；已在独立练习中完成一次真实工具调用验证。
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request


def _call(tool: str, **arguments) -> dict:
    return {"tool": tool, "arguments": arguments}


def _final(text: str) -> dict:
    return {"final": text}


class RulePlanner:
    """离线规则规划器（确定性、可测试，不是大模型）。"""

    _ACTION_RE = re.compile(r"让机器人(?:做|来|去)?(?:一下|一个|个)?([\u4e00-\u9fa5A-Za-z0-9]+)")
    _MULTI_RE = re.compile(
        r"先(?:查一下|查一查|查|问问|问一下|了解一下|看一下|看下)?"
        r"([^，,；;]+?)(?:[，,；;\s]*再|然后)"
        r"让机器人(?:做|来|去)?(?:一下|一个|个)?(.+)$"
    )

    @classmethod
    def _classify(cls, task: str):
        t = task.strip().rstrip("。！？!?.")
        if "先" in t and "再" in t and "让机器人" in t:
            m = cls._MULTI_RE.search(t)
            if m:
                return "multi", {"question": m.group(1).strip("，,；; "),
                                 "action": m.group(2).strip("，,；; ")}
        if "让机器人" in t:
            m = cls._ACTION_RE.search(t)
            action = m.group(1) if m else ""
            return "action", {"action": action}
        if "动作" in t and any(k in t for k in ("哪些", "支持", "列表", "会做")):
            return "actions", None
        if "机器人" in t and any(k in t for k in ("状态", "连接", "电量", "在线")):
            return "status", None
        return "kb", None

    def next_action(self, task, history, tool_schemas):
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        kind, extra = self._classify(task)

        if kind == "kb":
            if not tool_msgs:
                return _call("search_kb", query=task)
            obs = tool_msgs[0]["content"]
            if "error" in obs:
                return _final(f"知识库检索失败：{obs['error']}")
            if obs.get("found"):
                r = obs["results"][0]
                return _final(f"根据知识库《{r['title']}》：{r['text']}（来源：{r['chunk_id']}）")
            return _final("知识库中没有找到可靠资料，无法回答这个问题。")

        if kind == "status":
            if not tool_msgs:
                return _call("get_device_status")
            obs = tool_msgs[0]["content"]
            if "error" in obs:
                return _final(f"查询设备状态失败：{obs['error']}")
            state = "已连接" if obs.get("connected") else "未连接"
            return _final(f"设备当前{state}，电量 {obs.get('battery')}%，上次动作：{obs.get('last_action') or '无'}。")

        if kind == "actions":
            if not tool_msgs:
                return _call("get_robot_actions")
            obs = tool_msgs[0]["content"]
            if "error" in obs:
                return _final(f"查询动作列表失败：{obs['error']}")
            return _final("机器人支持的动作有：" + "、".join(obs.get("actions", [])) + "。")

        if kind == "action":
            action = extra["action"]
            if not tool_msgs:
                return _call("get_device_status")
            obs0 = tool_msgs[0]["content"]
            if "error" in obs0:
                return _final(f"无法获取设备状态：{obs0['error']}")
            if not obs0.get("connected"):
                return _final(f"当前设备未连接，无法执行动作「{action}」。")
            if len(tool_msgs) == 1:
                return _call("send_robot_command", action=action)
            obs1 = tool_msgs[1]["content"]
            if "error" not in obs1:
                return _final(f"已执行动作：{action}，设备当前已连接。")
            if len(tool_msgs) == 2:
                return _call("get_robot_actions")
            obs2 = tool_msgs[2]["content"]
            allowed = "、".join(obs2.get("actions", [])) if "error" not in obs2 else "（动作列表查询失败）"
            return _final(f"无法执行动作「{action}」：{obs1['error']}。机器人支持的动作有：{allowed}。")

        # multi：先查知识库，再执行机器人动作
        question = extra["question"]
        action = extra["action"]
        if not tool_msgs:
            return _call("search_kb", query=question)
        kb_obs = tool_msgs[0]["content"]
        if "error" in kb_obs:
            kb_text = f"知识库检索失败（{kb_obs['error']}）"
        elif kb_obs.get("found"):
            kb_text = kb_obs["results"][0]["text"]
        else:
            kb_text = "知识库未找到可靠资料"
        if len(tool_msgs) == 1:
            return _call("get_device_status")
        st = tool_msgs[1]["content"]
        if "error" in st:
            return _final(f"{kb_text}；查询设备状态失败：{st['error']}")
        if not st.get("connected"):
            return _final(f"{kb_text}；设备当前未连接，无法执行动作「{action}」。")
        if len(tool_msgs) == 2:
            return _call("send_robot_command", action=action)
        cmd = tool_msgs[2]["content"]
        if "error" in cmd:
            cmd_text = f"动作「{action}」执行失败：{cmd['error']}"
        else:
            cmd_text = f"已执行动作：{action}。"
        return _final(f"知识库结果：{kb_text} 设备已连接；{cmd_text}")


class LLMPlanner:
    """OpenAI 兼容接口的 LLM 工具调用规划器。

    环境变量：
      AGENT_LLM_API_KEY（或 DEEPSEEK_API_KEY）必填（不写入代码/日志）
      AGENT_LLM_BASE_URL 可选，默认 https://api.deepseek.com/v1
      AGENT_LLM_MODEL    可选，默认 deepseek-chat
    说明：接口按 OpenAI tools 格式实现，密钥从环境变量读取，不写入代码或日志。
    """

    def __init__(self, base_url=None, api_key=None, model=None, timeout_s=30):
        self.base_url = (base_url or os.environ.get("AGENT_LLM_BASE_URL")
                         or "https://api.deepseek.com/v1").rstrip("/")
        self.api_key = (api_key or os.environ.get("AGENT_LLM_API_KEY")
                        or os.environ.get("DEEPSEEK_API_KEY") or "")
        self.model = model or os.environ.get("AGENT_LLM_MODEL") or "deepseek-chat"
        self.max_tokens = int(os.environ.get("AGENT_LLM_MAX_TOKENS") or "512")
        self.timeout_s = timeout_s
        self.total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def next_action(self, task, history, tool_schemas):
        if not self.api_key:
            raise RuntimeError("未配置 AGENT_LLM_API_KEY，无法调用 LLMPlanner")
        messages = [
            {"role": "system", "content": "你是一个工具调用助手。根据用户任务选择调用工具或给出最终回答；不要编造工具执行结果。"},
            {"role": "user", "content": task},
        ]
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        for i, m in enumerate(tool_msgs):
            cid = f"call_{i}"
            messages.append({
                "role": "assistant", "content": None,
                "tool_calls": [{
                    "id": cid, "type": "function",
                    "function": {"name": m["name"],
                                 "arguments": json.dumps(m.get("arguments", {}), ensure_ascii=False)},
                }],
            })
            messages.append({
                "role": "tool", "tool_call_id": cid,
                "content": json.dumps(m["content"], ensure_ascii=False),
            })
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": [{"type": "function", "function": s} for s in tool_schemas],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"LLM 接口 HTTP 错误：{exc.code}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM 接口网络错误：{exc.reason}") from None
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"LLM 调用失败：{exc}") from None

        usage = body.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(usage.get(key), (int, float)):
                self.total_usage[key] += int(usage[key])
        msg = body["choices"][0]["message"]
        if msg.get("tool_calls"):
            fn = msg["tool_calls"][0]["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                raise RuntimeError("LLM 返回的 tool arguments 不是合法 JSON") from None
            return {"tool": fn["name"], "arguments": args}
        return {"final": msg.get("content") or ""}
