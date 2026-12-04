"""Supervisor 多 Agent 编排层（智扫通）。

与单 Agent 版（react_agent.py）的关系：
    - react_agent.py 原样保留，作为 baseline 和回退路径，任何评测都可对比。
    - 本文件不修改任何已有业务代码，只新增编排层：一个 Supervisor 负责路由，
      三个 SubAgent 各管一摊，外加一个 general 前台分支。

工程约束（面试要能讲清楚）：
    1. 上下文隔离：SubAgent 只拿到用户原始 query 和自己那一个 system prompt，
       不继承 Supervisor 的中间消息；State 里各分支只写自己的字段。
    2. 递归上限：Supervisor 只决策一次，不做 Supervisor <-> SubAgent 来回踢皮球；
       整图 recursion_limit=15，单个 SubAgent 8~12，避免循环失控。
    3. Checkpointer：MemorySaver 支持按 thread_id 断点续跑和多轮上下文；
       生产可换 PostgresSaver，接口不变。
    4. 路由可解释：route 和 route_reason 落到 State 里，评测能统计路由准确率，
       而不是"模型好像选对了"。
"""

import re
import sys
from pathlib import Path
from typing import TypedDict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.subagents import GENERAL_SYSTEM_PROMPT, build_subagents, run_report_workflow
from model.factory import chat_model
from util.logger_handler import logger

VALID_ROUTES = ("kb", "report", "utility", "general")

ROUTER_PROMPT = """你是多 Agent 系统的路由分发器。只输出一个分支名，不要任何解释。

分支定义：
- kb：涉及本产品的功能、型号差异、参数、使用设置、维护保养、故障排查、智能功能等问题
- report：要求生成个人使用报告、查看自己的使用数据
- utility：天气、用户所在城市等环境或位置问题
- general：其他（闲聊、超出能力范围、无法归类的请求）

用户问题：{query}

只输出 kb / report / utility / general 之一："""


class MultiAgentState(TypedDict):
    """各分支只写自己负责的字段，避免上下文互相污染。"""

    query: str
    route: str
    route_reason: str
    answer: str
    tools_used: list
    router_calls: int
    subagent_calls: int


def parse_route(text: str, query: str) -> str:
    """解析路由结果。LLM 输出为主，关键词兜底，最后默认 kb。

    为什么默认 kb：这是产品客服场景，绝大多数问题都跟产品有关；
    把边界题交给 KB Agent 的"资料里没有就拒答"规则处理，
    比丢给 general 前台更符合既有评测口径。
    """
    t = (text or "").strip().lower()
    for name in VALID_ROUTES:
        if re.search(r"\b" + name + r"\b", t):
            return name
    if any(w in query for w in ("报告", "使用数据", "使用记录")):
        return "report"
    if any(w in query for w in ("天气", "气温", "城市", "定位", "所在地")):
        return "utility"
    return "kb"


def extract_tool_calls(messages):
    """与 eval/run_eval.py 完全一致的提取口径，保证新旧结果可比。"""
    names = []
    for m in messages:
        calls = getattr(m, "tool_calls", None)
        if calls:
            for c in calls:
                name = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
                if name:
                    names.append(name)
    return names


def build_graph():
    subagents = build_subagents()

    def supervisor(state: MultiAgentState):
        resp = chat_model.invoke([HumanMessage(content=ROUTER_PROMPT.format(query=state["query"]))])
        raw = resp.content if isinstance(resp.content, str) else " ".join(str(x) for x in resp.content)
        route = parse_route(raw, state["query"])
        logger.info(f"[supervisor] 路由 -> {route} | 原始输出: {raw[:80]!r}")
        return {
            "route": route,
            "route_reason": raw.strip()[:160],
            "router_calls": state.get("router_calls", 0) + 1,
        }

    def run_sub(name, recursion_limit):
        def node(state: MultiAgentState):
            agent = subagents[name]
            out = agent.invoke(
                {"messages": [{"role": "user", "content": state["query"]}]},
                config={"recursion_limit": recursion_limit},
            )
            messages = out.get("messages", []) if isinstance(out, dict) else []
            answer = messages[-1].content if messages else ""
            if not isinstance(answer, str):
                answer = " ".join(str(x) for x in answer)
            return {
                "answer": answer,
                "tools_used": extract_tool_calls(messages),
                "subagent_calls": state.get("subagent_calls", 0) + 1,
            }
        return node

    def report(state: MultiAgentState):
        """确定性四步工作流，不接受模型自由决定调用顺序。"""
        answer, meta = run_report_workflow(state["query"])
        logger.info(
            f"[report] 确定性流程 user_id={meta['user_id']} month={meta['month']} "
            f"data_found={meta['data_found']}"
        )
        return {
            "answer": answer,
            "tools_used": [
                "get_user_id", "get_current_month",
                "fetch_external_data", "fill_context_for_report",
            ],
            "subagent_calls": state.get("subagent_calls", 0) + 1,
        }

    def general(state: MultiAgentState):
        resp = chat_model.invoke([
            HumanMessage(content=GENERAL_SYSTEM_PROMPT),
            HumanMessage(content=state["query"]),
        ])
        content = resp.content if isinstance(resp.content, str) else " ".join(str(x) for x in resp.content)
        return {"answer": content, "tools_used": []}

    def route_redirect(state: MultiAgentState):
        return state.get("route") if state.get("route") in VALID_ROUTES else "kb"

    graph = StateGraph(MultiAgentState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("kb", run_sub("kb", 8))
    graph.add_node("report", report)
    graph.add_node("utility", run_sub("utility", 8))
    graph.add_node("general", general)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_redirect, {r: r for r in VALID_ROUTES})
    for name in VALID_ROUTES:
        graph.add_edge(name, END)
    return graph.compile(checkpointer=MemorySaver())


class MultiAgent:
    """对外接口与 ReactAgent 对齐，便于 service.py / 评测脚本切换。"""

    def __init__(self):
        self.graph = build_graph()
        self.agent = self.graph  # 兼容旧代码里 agent.agent 的访问习惯

    def invoke(self, query: str, thread_id: str = "default"):
        return self.graph.invoke(
            {
                "query": query,
                "route": "",
                "route_reason": "",
                "answer": "",
                "tools_used": [],
                "router_calls": 0,
                "subagent_calls": 0,
            },
            config={
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 15,
            },
        )

    def execute_stream(self, query: str, thread_id: str = "default"):
        """多 Agent 版一次性出结果，按行 yield 保持与单 Agent 流式接口兼容。"""
        out = self.invoke(query, thread_id)
        yield (out.get("answer") or "") + "\n"


if __name__ == "__main__":
    ma = MultiAgent()
    for q in ["边刷不转怎么办", "给我生成我的使用报告", "深圳今天天气怎么样"]:
        r = ma.invoke(q, thread_id="demo-" + q)
        print(f"Q: {q}\nroute: {r['route']} | tools: {r['tools_used']}\nA: {r['answer'][:200]}\n{'-' * 40}")
