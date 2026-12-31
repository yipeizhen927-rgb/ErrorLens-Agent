import json
import logging
import re
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from typing import Annotated, Literal, TypedDict

from langchain.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langgraph.graph import END, START, MessagesState, StateGraph, add_messages
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from analysis_tools import (
    SOURCE,
    DatasetSpec,
    compare_groups,
    dataset_spec,
    inspect_injected,
    inspect_samples,
    inspect_snapshot,
    load_samples,
    rank_errors,
    read_snapshot,
)
from clarification import RESTART, available_options, clarification_text
from llm_model import (
    DecisionError,
    DeepSeekAgent,
    SummaryError,
    audit,
    create_client,
    error_category,
)
from report import build_facts
from report_selection import HINT, Selection, parse_report_selection, report_notice, studio_prompt, visible_facts

logger = logging.getLogger(__name__)
MAX_STEPS = 8


class AgentInput(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    request: str
    dataset: str


class AgentState(MessagesState, total=False):
    request: str
    dataset: str
    dataset_meta: dict
    precheck: dict
    source: str
    data: list[dict]
    steps: int
    action: Literal["tools", "clarify", "finish"] | None
    options: list[str]
    diagnostic: dict
    notice: str
    sufficient: bool
    recommended: list[str]
    report_notice: str
    report_error: str
    selection: Selection | None
    failure: str | None
    result: dict | None


BUSINESS_TOOLS = [rank_errors, inspect_samples, compare_groups]


def checked_call(request, execute):
    # 在 ToolNode 边界校验业务载荷，成功和失败均保留原调用 ID。
    call = request.tool_call
    result = {
        "tool_name": call["name"],
        "task": call["args"]["task"],
        "status": "error",
        "data": {},
        "evidence": [],
        "error": None,
    }
    try:
        reply = execute(request)
    except ValueError as exc:
        result["error"] = str(exc)
    except Exception:
        logger.debug("工具执行失败", exc_info=True)
        result["error"] = "工具执行失败"
    else:
        try:
            payload = json.loads(reply.text)
            if (
                reply.status != "success"
                or not isinstance(payload, dict)
                or not isinstance(payload.get("data"), dict)
                or not isinstance(payload.get("evidence"), list)
                or not all(isinstance(x, str) for x in payload["evidence"])
            ):
                raise ValueError
            result.update(
                status="success", data=payload["data"], evidence=payload["evidence"]
            )
        except (ValueError, TypeError, AttributeError):
            result["error"] = "工具返回格式异常"
    return ToolMessage(
        content=json.dumps(result, ensure_ascii=False),
        name=call["name"],
        tool_call_id=call["id"],
        status=result["status"],
    )


def load_data(state: AgentState, *, samples, source, snapshot=None):
    # 新请求重置历史；Command 恢复不会经过本节点。
    messages = state.get("messages", [])
    # 同一线程的新聊天消息优先于上一次保留的 request。
    raw = state.get("request")
    if messages and isinstance(messages[-1], HumanMessage):
        raw = messages[-1].text
    request = raw.strip() if isinstance(raw, str) else ""
    requested = state.get("dataset")
    if requested is not None and (
        not isinstance(requested, str)
        or not requested
        or "/" in requested
        or "\\" in requested
    ):
        raise ValueError("dataset 须为 data 目录内的 CSV 文件名。")
    spec = source if isinstance(source, DatasetSpec) else dataset_spec(source)
    if requested and requested != spec.filename:
        spec = dataset_spec(requested)
        samples = None
    if samples is None:
        snapshot = read_snapshot(spec) if snapshot is None else snapshot
        check = inspect_snapshot(spec, snapshot)
        rows = (
            load_samples(spec, snapshot=snapshot)
            if check["dataset_status"] == "ready"
            else []
        )
    else:
        rows = deepcopy(samples)
        check = inspect_injected(spec, rows)
        if check["dataset_status"] != "ready":
            rows = []
    path = f"data/{spec.filename}"
    meta = {
        **asdict(spec),
        "source": path,
        "rows": check["row_count"],
        "fields": check["fields"],
        "simulated": spec.filename.startswith("simulated_"),
    }
    return {
        "request": request,
        "data": rows,
        "dataset": spec.filename,
        "dataset_meta": meta,
        "precheck": check,
        "source": path,
        "steps": 0,
        "diagnostic": {},
        "notice": "",
        "sufficient": False,
        "recommended": [],
        "report_notice": "",
        "report_error": "",
        "selection": None,
        "result": None,
        "failure": None,
        "action": None,
        "options": [],
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            HumanMessage(content=request),
        ],
    }


def clarify_message(state, message=None, *, limit=5):
    check = state["precheck"]
    choices = available_options(check, state["dataset_meta"], state["data"], limit=limit)
    keys = message.additional_kwargs.get("options", []) if message else []
    options = list(
        dict.fromkeys(
            choices[key] for key in keys if isinstance(key, str) and key in choices
        )
    )
    if not 2 <= len(options) <= 4:
        options = list(choices.values())[:4]
    question = message.text if message else "你希望如何继续？"
    return AIMessage(
        content=clarification_text(check, state["dataset_meta"], question),
        additional_kwargs={"options": options},
    )


def agent(state: AgentState, *, model, tools, web=False):
    limit = 10 if web else 5
    incomplete = state["precheck"]["dataset_status"] != "ready"
    if incomplete and state["steps"]:
        # 恢复文本不能替换文件或修改预检查。结束本次任务，避免重复询问。
        return {
            "action": None,
            "failure": "dataset_incomplete",
            "notice": "数据不完整，当前分析已停止。" + RESTART,
        }
    if any(
        isinstance(m, ToolMessage) and m.status == "error" for m in state["messages"]
    ):
        return {"failure": "tool_error", "action": None, "steps": state["steps"]}

    steps = state["steps"] + 1
    try:
        action, message = model.decide(
            state["messages"],
            rows=state["data"],
            turn=steps,
            dataset_meta={
                **state["dataset_meta"],
                "precheck": state["precheck"],
                **({"默认排名范围": "未指定排名数量时使用前10名，样本不足则取全部。明确指定数量时按用户要求。"} if web else {}),
                "available_options": available_options(
                    state["precheck"], state["dataset_meta"], state["data"], limit=limit
                ),
            },
        )
        if (
            not isinstance(message, AIMessage)
            or message.invalid_tool_calls
            or action not in ("tools", "clarify", "finish")
            or bool(message.tool_calls) != (action == "tools")
        ):
            raise DecisionError("decision_format", "action_message_mismatch")
        if incomplete and action != "clarify":
            raise DecisionError("decision_format", "incomplete_dataset")
        if action == "clarify":
            message = clarify_message(state, message, limit=limit)
        # 同一决策可并列请求独立工具。逐项校验后再交给 ToolNode。
        seen = set()
        for call in message.tool_calls:
            task = call["args"].get("task")
            if (
                not call["id"]
                or call["id"] in seen
                or call["name"] not in {t.name for t in tools}
                or not isinstance(task, str)
                or not task.strip()
            ):
                raise DecisionError("tool_arguments", "name_id_or_task")
            seen.add(call["id"])
    except Exception as exc:
        audit("agent", steps, exc, "stop")
        diagnostic = {
            "node": "agent",
            "turn": steps,
            "category": error_category(exc),
            "exception": type(exc.__cause__ or exc).__name__,
            "shape": getattr(exc, "shape", "-"),
        }
        if incomplete:
            return {
                "action": "clarify",
                "steps": steps,
                "diagnostic": diagnostic,
                "messages": [clarify_message(state, limit=limit)],
            }
        enough, detail = evidence_status(state)
        return {
            "steps": steps,
            "failure": "model_error",
            "action": None,
            "diagnostic": diagnostic,
            "sufficient": enough,
            "notice": "决策中断（" + diagnostic["category"] + "）。" + detail,
        }

    # 最后一次决策只能完成，不能写入无法执行和配对的工具请求。
    if steps >= MAX_STEPS and action != "finish":
        return {"steps": steps, "failure": "step_limit", "action": None}
    return {"action": action, "messages": [message], "steps": steps}


def evidence_status(state):
    """Conservatively match requested operations and sample scope to successful receipts."""
    request = " ".join(m.text for m in state["messages"] if isinstance(m, HumanMessage))
    receipts = [
        json.loads(m.text)
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.status == "success"
    ]
    ranked = [r["data"]["ranking"] for r in receipts if r["tool_name"] == "rank_errors"]
    inspected = {
        row["sample_id"]
        for r in receipts
        if r["tool_name"] == "inspect_samples"
        for row in r["data"]["samples"]
    }
    groups = [
        set(r["data"]["selected_ids"])
        for r in receipts
        if r["tool_name"] == "compare_groups" and r["data"]["features"]
    ]
    ids = {
        row["sample_id"]
        for row in state["data"]
        if re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(row["sample_id"]) + r"(?![A-Za-z0-9_])",
            request,
        )
    }
    k = re.search(r"(?:最大(?:的)?|前|top)\s*(\d+)", request, re.I)
    rank_needed = bool(k or re.search("排名|最大|排序", request))
    scope = next((v for v in reversed(ranked) if not k or len(v) == int(k[1])), [])
    ids.update(r["sample_id"] for r in scope)
    checks = {}
    if rank_needed:
        checks["指定范围的误差排名"] = bool(scope)
    if re.search("回查|核查|原始|验证|原因", request):
        checks["目标样本的原始记录"] = bool(ids) and ids <= inspected
    if re.search("对比|比较|特征差异", request):
        if (
            len(ids) == 2
            and not rank_needed
            and not re.search("其余|其他|对照组|分组", request)
        ):
            checks["指定样本的原始记录"] = ids <= inspected
        else:
            checks["目标组与其余样本的特征对比"] = bool(ids) and ids in groups
    missing = [k for k, v in checks.items() if not v]
    if not checks or missing:
        return False, "未完成或无法确认：" + "、".join(
            missing or ["请求范围及所需证据"]
        ) + "。已保留现有回执。"
    return True, "已有回执覆盖" + "、".join(
        checks
    ) + "，可基于这些证据确认报告；本次决策已降级。"


def route_agent(state: AgentState):
    if state["failure"]:
        if state.get("sufficient") and state["selection"] is None:
            return "report_plan"
        return "finalize"
    if state["action"] == "finish":
        return "finalize" if state["selection"] is not None else "report_plan"
    return state["action"]


def clarify(state: AgentState):
    message = state["messages"][-1]
    reply = interrupt(
        {
            "kind": "clarify",
            "precheck": state["precheck"],
            "question": message.text,
            "options": message.additional_kwargs.get("options", []),
        }
    )
    # Studio 的恢复输入可能是文本、JSON 字符串或包含 answer 的对象。
    if isinstance(reply, str) and reply.lstrip().startswith(('"', "{")):
        try:
            reply = json.loads(reply)
        except json.JSONDecodeError:
            pass
    if isinstance(reply, dict):
        reply = reply.get("answer")
    text = reply.strip() if isinstance(reply, str) else ""
    return {"messages": [HumanMessage(content=text)]}


def report_plan(state: AgentState, *, model, web=False):
    labels = {
        "rank_errors": "误差排名",
        "inspect_samples": "原始样本",
        "compare_groups": "特征对比",
    }
    receipts = [
        json.loads(m.text)
        for m in state["messages"]
        if isinstance(m, ToolMessage) and m.status == "success"
    ]
    options = list(
        dict.fromkeys(labels.get(r["tool_name"], "工具记录") for r in receipts)
    )
    recommended = options
    if options:
        catalog = list(options)
        if "原始样本" in catalog:
            catalog.append("原始行与误差核验")
            inspected = {
                row["sample_id"]
                for r in receipts
                if r["tool_name"] == "inspect_samples"
                for row in r["data"]["samples"]
            }
            if len(inspected) == 2 and any(
                re.search("比较|对比|差值", m.text)
                for m in state["messages"]
                if isinstance(m, HumanMessage)
            ):
                catalog.append("样本差值")
        if "特征对比" in catalog and "原始样本" in catalog:
            catalog.extend(["偏差原因假设", "进一步核查建议"])
        try:
            options, recommended = model.recommend(
                state["messages"], receipts, catalog, dataset_meta=state["dataset_meta"]
            )
        except Exception as exc:
            audit("report_plan", state["steps"], exc, "fallback")
    if web:
        from report_selection import REASONS
        options = list(dict.fromkeys([*options, *(name for name in REASONS if name != "样本差值")]))
    return {
        "options": options,
        "recommended": recommended,
        "report_notice": report_notice(
            state["dataset_meta"], receipts, recommended, state.get("notice", "")
        ),
    }


def report_confirm(state: AgentState, *, model, studio=False, web=False):
    prompt = {
        "kind": "report_confirm",
        "options": state["options"],
        "recommended": state["recommended"],
        "notice": state["report_notice"],
        "hint": HINT,
    }
    if state.get("report_error"):
        prompt["error"] = state["report_error"]
    raw = interrupt(studio_prompt(prompt) if studio else prompt)
    try:
        choice = parse_report_selection(raw, state["options"], state["recommended"], model)
    except ValueError as exc:
        # 用新检查点重入同一节点，避免恢复时重放之前失败的模型请求。
        return {"report_error": str(exc)}
    accepted = {"selection": choice, "report_error": ""}
    if not choice["extra"]:
        return accepted
    if web:
        # Formatting instructions already reach SUMMARY via selection. Additional
        # data requests keep the original decision path, including mixed requests.
        extra = choice["extra"]
        needs_data = re.search(r"回查|查找|查询|调取|重新计算|统计|筛选|比较|核对|检查|分析|计算", extra)
        presentation = re.search(r"图表|画图|绘图|分布图|散点图|折线图|柱状图|直方图|简短|精简|简洁|分段|列表|列出|注明|标注|说明核查建议", extra)
        if presentation and not needs_data:
            return {**accepted, "action": "finish"}
    if state["steps"] >= MAX_STEPS:
        return {**accepted, "failure": "step_limit"}
    if not web and re.search(r"图表|图形|画图|绘图|制图|对比图|分布图|散点图|折线图|柱状图|直方图|可视化", choice["extra"]):
        # 图表是报告呈现需求，不交给业务工具反复尝试。
        return {
            **accepted,
            "action": "finish",
            "notice": state.get("notice", "") + "已记录追加要求，当前版本仅支持文字报告，无法绘制图表。",
        }
    return {
        **accepted,
        "failure": None,
        "sufficient": False,
        "action": None,
        "messages": [HumanMessage(content=choice["extra"])],
    }


def route_confirm(state: AgentState):
    if state["report_error"]:
        return "report_confirm"
    if state["failure"] or state["action"] == "finish" or not state["selection"]["extra"]:
        return "finalize"
    return "agent"


def finalize(state: AgentState, *, model):
    results = [
        json.loads(m.text) for m in state["messages"] if isinstance(m, ToolMessage)
    ]
    status = state["failure"] or ("degraded" if state.get("notice") else "completed")
    diagnostic = dict(state.get("diagnostic", {}))
    facts = build_facts(results, state.get("selection"), state["dataset_meta"])
    explanation = None
    if not state["failure"] or state.get("sufficient"):
        try:
            explanation = model.explain(
                state["messages"],
                state["selection"],
                results,
                dataset_meta=state["dataset_meta"],
                facts=facts,
                diagnostic=diagnostic,
            )
        except Exception as exc:
            audit("finalize", state["steps"], exc, "summary_failed")
            if status == "completed":
                status = "explanation_error"
            diagnostic.pop("summary_correction", None)
            if diagnostic:
                diagnostic = {"previous": diagnostic}
            diagnostic.update(
                node="finalize",
                category=error_category(exc),
                exception=type(exc.__cause__ or exc).__name__,
                stage="summary_failed",
                reason=exc.reason if isinstance(exc, SummaryError) else "解释生成失败",
                retries=exc.retries if isinstance(exc, SummaryError) else 0,
            )
            explanation = {
                "facts": facts,
                "hypotheses": "AI原因解释未能通过生成或校验。",
                "checks": "请结合已提供的数据事实继续核查。",
            }
    elif facts:
        explanation = {
            "facts": facts,
            "hypotheses": "任务未完成，现有证据不足以解释原因。",
            "checks": "请核查未完成的分析步骤和工具回执。",
        }
    result = {
        "mode": model.mode,
        "model": model.name,
        "explanation": explanation,
        "calls": [
            {"name": c["name"], "args": c["args"]}
            for m in state["messages"]
            if isinstance(m, AIMessage)
            for c in m.tool_calls
        ],
        "status": status,
        "notice": state.get("notice", ""),
        "diagnostic": diagnostic,
        "request": state["request"],
        "dataset": state["dataset_meta"],
        "precheck": state["precheck"],
        "agent_steps": state["steps"],
        "tool_calls": len(results),
        "tool_results": results,
        "report": state["selection"],
        "observations": [
            r["error"] or f"{r['tool_name']} 已完成「{r['task']}」" for r in results
        ],
    }
    display = render_report(result, options=state["options"], recommended=state["recommended"])
    return {"result": result, "messages": [AIMessage(content=display)]}


def render_report(result, *, options=(), recommended=()):
    parts = []
    if result["notice"]:
        parts.append(result["notice"])
    explanation = result["explanation"]
    if explanation:
        if result["status"] == "tool_error":
            parts.append("工具执行失败，分析未完成。")
        elif result["status"] == "step_limit":
            parts.append("已达到决策轮次上限，分析未完成。")
        sections = (result.get("report") or {}).get("sections", [])
        edited = bool(sections) and sections != recommended
        if edited:
            explanation = {**explanation, "facts": visible_facts(explanation["facts"], sections, options)}
        for key, title, option in (
            ("facts", "观察事实", None),
            ("hypotheses", "可能原因", "偏差原因假设"),
            ("checks", "核查建议", "进一步核查建议"),
        ):
            if edited and option in options and option not in sections and result["status"] == "completed":
                continue
            parts.append(f"**{title}**\n\n{explanation[key]}")
    else:
        status = {
            "tool_error": "工具执行失败，分析未完成。",
            "step_limit": "已达到决策轮次上限，分析未完成。",
            "explanation_error": "报告生成或证据校验失败，请查看工具回执。",
            "model_error": "模型决策中断，分析未完成。",
        }
        if not parts:
            parts.append(status.get(result["status"], "分析已完成。"))
        parts.extend(result["observations"])
    return "\n\n".join(parts)


def build_graph(client=None, *, samples=None, source=SOURCE, checkpointer=None, studio=False):
    if client is None:
        client = create_client()
    model = DeepSeekAgent(client, BUSINESS_TOOLS)
    return compile_graph(model, BUSINESS_TOOLS, samples, source, checkpointer, studio=studio)


def compile_graph(model, tools, samples, source, checkpointer, *, studio=False, snapshot=None, web=False):
    graph = StateGraph(AgentState, input_schema=AgentInput)
    graph.add_node("load_data", partial(load_data, samples=samples, source=source, snapshot=snapshot))
    graph.add_node("agent", partial(agent, model=model, tools=tools, web=web))
    graph.add_node(
        "tools", ToolNode(tools, handle_tool_errors=False, wrap_tool_call=checked_call)
    )
    graph.add_node("clarify", clarify)
    graph.add_node("report_plan", partial(report_plan, model=model, web=web))
    graph.add_node("report_confirm", partial(report_confirm, model=model, studio=studio, web=web))
    graph.add_node("finalize", partial(finalize, model=model))

    graph.add_edge(START, "load_data")
    graph.add_edge("load_data", "agent")
    graph.add_conditional_edges(
        "agent", route_agent, ["tools", "clarify", "report_plan", "finalize"]
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("clarify", "agent")
    graph.add_edge("report_plan", "report_confirm")
    graph.add_conditional_edges("report_confirm", route_confirm, ["report_confirm", "agent", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
