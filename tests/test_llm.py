"""不联网的适配层回归测试。真实验收见 verify_deepseek.py。"""

import json
import unittest
from unittest.mock import Mock

from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from llm_model import DeepSeekAgent, validate_summary
from workflow import BUSINESS_TOOLS, build_graph


def request(name, call_id):
    return {
        "name": name,
        "id": call_id,
        "args": {"task": "核查样本", "sample_ids": ["PV04", "PV11"]},
    }


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(model_name="adapter-test")
        self.decision = self.client.bind_tools.return_value.invoke
        self.config = {"configurable": {"thread_id": "test"}}

    def test_no_mock_tools(self):
        graph = build_graph(self.client, checkpointer=InMemorySaver())
        tools = self.client.bind_tools.call_args.args[0]
        self.assertEqual(
            {t.name for t in tools},
            {"inspect_samples", "rank_errors", "compare_groups"},
        )
        self.decision.return_value = AIMessage(
            content="", tool_calls=[request("mock_analyze", "x")]
        )
        result = graph.invoke({"request": "回查"}, self.config)["result"]
        self.assertEqual(result["status"], "model_error")
        self.assertEqual(result["tool_calls"], 0)

    def test_clarify(self):
        self.decision.return_value = AIMessage(
            content='{"action":"clarify","question":"想检查哪些样本？"}'
        )
        state = build_graph(self.client, checkpointer=InMemorySaver()).invoke(
            {"request": "帮我分析"}, self.config
        )
        self.assertEqual(state["__interrupt__"][0].value["kind"], "clarify")

    def test_two_calls_one_decision_and_summary(self):
        self.decision.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    request("inspect_samples", "a"),
                    request("compare_groups", "b"),
                ],
            ),
            AIMessage(content='{"action":"finish"}'),
        ]
        self.client.invoke.return_value = AIMessage(
            content=json.dumps(
                {
                    "evidence_ids": ["E1", "E2"],
                    "hypotheses": "无法确认因果",
                    "checks": "核对遮挡记录",
                }
            )
        )
        graph = build_graph(self.client, checkpointer=InMemorySaver())
        graph.invoke({"request": "回查并比较"}, self.config)
        result = graph.invoke(Command(resume={"sections": ["原始样本"]}), self.config)[
            "result"
        ]
        self.assertEqual((result["agent_steps"], result["tool_calls"]), (2, 2))
        self.assertIn("PV04", result["explanation"]["facts"])
        self.assertIn("shade_pct 48.0%", result["explanation"]["facts"])
        context = json.loads(self.client.invoke.call_args.args[0][-1].text)
        self.assertEqual(context["selection"]["sections"], ["原始样本"])
        self.assertEqual(len(context["receipts"]), 2)

    def test_invalid_references(self):
        for ids, text in [
            (["E99"], "待核实"),
            (["E1"], "E99 未核实"),
            ([], "待核实"),
            ("E1", "待核实"),
        ]:
            with self.subTest(ids=ids, text=text), self.assertRaises(ValueError):
                validate_summary(
                    {"hypotheses": text, "checks": "复核", "evidence_ids": ids},
                    {"E1": {"sample_id": "PV04", "shade_pct": 48}},
                )

    def test_recover_non_json(self):
        self.decision.return_value = AIMessage(content="请指定样本")
        self.client.invoke.return_value = AIMessage(
            content='{"action":"clarify","question":"请指定样本"}'
        )
        action, _ = DeepSeekAgent(self.client, BUSINESS_TOOLS).decide(
            [HumanMessage(content="请分析")]
        )
        self.assertEqual(action, "clarify")


class RankedBatchTests(unittest.TestCase):
    def test_overlapping_feature_requests_execute_once(self):
        from langchain.messages import ToolMessage

        model = DeepSeekAgent(Mock(model_name="test"), BUSINESS_TOOLS)
        option = "比较误差最大的 2 个样本与其余样本的温度均值差异"
        messages = [
            AIMessage(content="选择方向", additional_kwargs={"options": [option]}),
            HumanMessage(content=option),
            ToolMessage(
                content=json.dumps(
                    {
                        "tool_name": "rank_errors",
                        "data": {
                            "top_k": 2,
                            "ranking": [{"sample_id": "PV04"}, {"sample_id": "PV11"}],
                        },
                    }
                ),
                tool_call_id="rank",
            ),
        ]
        rows = [{"sample_id": sid} for sid in ("PV04", "PV11", "PV17")]
        calls = [
            request("inspect_samples", "a"),
            request("compare_groups", "b"),
            request("compare_groups", "c"),
        ]
        calls[-1]["args"]["task"] = "同时比较辐照度"
        _, batch = model.validate_calls(
            AIMessage(content="", tool_calls=calls), messages, rows
        )
        self.assertEqual([c["id"] for c in batch.tool_calls], ["a", "b"])
        calls[-1]["args"]["sample_ids"] = ["PV04", "PV17"]
        from llm_model import DecisionError

        with self.assertRaises(DecisionError):
            model.validate_calls(
                AIMessage(content="", tool_calls=calls), messages, rows
            )
