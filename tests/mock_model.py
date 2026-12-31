"""仅用关键词和工具回执决定下一步，所有数值由工具计算。"""

import json
import re
from typing import Literal
from uuid import uuid4

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import workflow

Action = Literal["tools", "clarify", "finish"]


def call(name: str, task: str, **args) -> tuple[Action, AIMessage]:
    return "tools", AIMessage(
        content="",
        tool_calls=[{"id": uuid4().hex, "name": name, "args": {"task": task, **args}}],
    )


def decide(
    messages: list[BaseMessage], rows, dataset_meta=None
) -> tuple[Action, AIMessage]:
    last = messages[-1]
    if isinstance(last, ToolMessage):
        result = json.loads(last.text)
        name, task, data = result["tool_name"], result["task"], result["data"]
        if name == "mock_analyze" and task == "多工具分析":
            return call("mock_verify", task)
        if name == "rank_errors" and re.search(
            r"核对|回查|原因|对比|比较|分析|最大|前|top|高误差", task, re.IGNORECASE
        ):
            ids = [r["sample_id"] for r in data["ranking"]]
            return call("inspect_samples", task, sample_ids=ids)
        if name == "inspect_samples":
            ids = [r["sample_id"] for r in data["samples"]]
            if len(ids) < data["total"] and (
                not any(sid in task for sid in ids) or re.search("比较|对比", task)
            ):
                return call("compare_groups", task, sample_ids=ids)
        return "finish", AIMessage(content="本轮分析已完成。")

    task = last.text.strip()
    meta = dataset_meta or {}
    check = meta.get("precheck", {})
    if check.get("dataset_status") == "incomplete":
        return "clarify", AIMessage(
            content="你希望先检查数据结构还是修正源文件？",
            additional_kwargs={"options": list(meta["available_options"])},
        )
    if task.rstrip("。！") in {
        "",
        "帮我分析",
        "帮我分析一下",
        "帮我分析一下这份数据",
        "信息不足",
    }:
        options = ["rank", "inspect"]
        if "compare" in meta.get("available_options", {}):
            options.insert(0, "compare")
        return "clarify", AIMessage(
            content="你希望优先检查哪项预测偏差？",
            additional_kwargs={"options": options},
        )
    # 仅保留旧工作流的测试触发词。
    if task in {"多工具分析", "工具失败", "异常返回", "对比历史"}:
        return call("mock_analyze", task)
    ids = [
        token
        for token in re.split(r"[\s、,，]+", task)
        if token in {row["sample_id"] for row in rows}
    ]
    if task.startswith("回查") and not ids:
        ids = [task.removeprefix("回查").strip()]
    if ids:
        return call("inspect_samples", task, sample_ids=ids)
    match = re.search(r"(?:top|前|最大(?:的)?|取)\s*(-?\d+)", task, re.IGNORECASE)
    return call("rank_errors", task, top_k=int(match[1]) if match else 3)


@tool
def mock_analyze(task: str, runtime: ToolRuntime) -> dict:
    """模拟分析，支持故障演示。"""
    if task == "工具失败":
        raise RuntimeError("模拟执行失败")
    if task == "异常返回":
        return {"data": None}
    return {"data": {"count": len(runtime.state["data"])}, "evidence": ["模拟输入记录"]}


@tool
def mock_verify(task: str, runtime: ToolRuntime) -> dict:
    """核对上一条工具回执中的模拟记录数。"""
    previous = json.loads(runtime.state["messages"][-2].text)
    matched = previous["data"]["count"] == len(runtime.state["data"])
    return {
        "data": {"matched": matched},
        "evidence": ["mock_analyze.count", "模拟输入记录"],
    }


class MockAgent:
    mode = "mock"
    name = None

    def decide(self, messages, *, rows, turn, dataset_meta=None):
        return decide(messages, rows, dataset_meta)

    def recommend(self, messages, receipts, catalog, dataset_meta=None):
        return catalog, catalog

    def explain(
        self,
        messages,
        selection,
        results,
        dataset_meta=None,
        *,
        facts=None,
        diagnostic=None,
    ):
        return (
            {"facts": facts, "hypotheses": "测试模式", "checks": "核对回执"}
            if facts
            else None
        )


def build_graph(samples=None):
    tools = [*workflow.BUSINESS_TOOLS, mock_analyze, mock_verify]
    return workflow.compile_graph(
        MockAgent(), tools, samples, workflow.SOURCE, InMemorySaver()
    )
