"""Decision recovery, evidence coverage and interrupt/resume regressions."""

import json
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain.messages import AIMessage, ToolMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from llm_model import create_client
from workflow import build_graph


def msg(obj):
    return AIMessage(content=json.dumps(obj, ensure_ascii=False))


def inspect():
    return AIMessage(
        content="",
        tool_calls=[
            dict(
                name="inspect_samples",
                args={"task": "回查", "sample_ids": ["PV17"]},
                id="tool1",
            )
        ],
    )


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(model_name="test")
        self.native = self.client.bind_tools.return_value.invoke
        self.graph = build_graph(self.client, checkpointer=InMemorySaver())
        self.cfg = {"configurable": {"thread_id": "recovery"}}

    def run_graph(self, payload):
        return self.graph.invoke(payload, self.cfg)

    def test_bad_json_and_invalid_shape(self):
        for first, kind in [
            (AIMessage(content="bad"), "json_parse"),
            (msg({"action": "unknown"}), "decision_format"),
        ]:
            self.native.return_value = first
            self.client.invoke.return_value = first
            state = self.run_graph({"request": "分析"})
            self.assertEqual(state["diagnostic"]["category"], kind)
            self.assertFalse(state["result"]["tool_calls"])
            self.assertIn("未完成", state["result"]["notice"])

    def test_duplicate_repaired_without_replaying(self):
        self.native.side_effect = [inspect(), inspect()]
        self.client.invoke.side_effect = [
            msg({"action": "finish"}),
            msg(
                {
                    "options": ["原始行与误差核验", "无工具栏目"],
                    "recommended": ["原始行与误差核验"],
                }
            ),
            msg(dict(evidence_ids=["E1"], hypotheses="证据有限", checks="检查记录")),
        ]
        q = self.run_graph({"request": "回查 PV17"})["__interrupt__"][0].value
        self.assertEqual(q["recommended"], ["原始行与误差核验"])
        state = self.run_graph(Command(resume={"sections": q["options"]}))
        self.assertEqual(
            [m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)],
            ["tool1"],
        )
        self.assertEqual(state["result"]["status"], "completed")

    def test_tool_arguments_repaired(self):
        bad = AIMessage(
            content="",
            tool_calls=[
                dict(
                    name="rank_errors", args={"task": "排名", "top_k": "很多"}, id="bad"
                )
            ],
        )
        self.native.side_effect = [bad, msg({"action": "finish"})]
        self.client.invoke.side_effect = [
            msg(
                {
                    "action": "tools",
                    "calls": [
                        {"name": "rank_errors", "args": {"task": "排名", "top_k": 5}}
                    ],
                }
            ),
            msg({}),
        ]
        q = self.run_graph({"request": "前5名"})["__interrupt__"][0].value
        self.assertEqual(q["options"], ["误差排名"])
        self.assertEqual(
            self.graph.get_state(self.cfg).values["messages"][-2].name, "rank_errors"
        )

    def test_interrupted_decision_with_verified_scope(self):
        self.native.side_effect = [inspect(), TimeoutError("sensitive-marker")]
        self.client.invoke.side_effect = [
            msg({}),
            msg(dict(evidence_ids=["E1"], hypotheses="待核实", checks="检查记录")),
        ]
        with self.assertLogs(level="WARNING") as log:
            q = self.run_graph({"request": "回查 PV17"})["__interrupt__"][0].value
        self.assertNotIn("sensitive-marker", str(log.output))
        self.assertIn("降级", q["notice"])
        result = self.run_graph(Command(resume={"sections": q["options"]}))["result"]
        self.assertEqual(result["diagnostic"]["category"], "api_request")
        self.assertEqual(result["tool_calls"], 1)
        self.assertIsNotNone(result["explanation"])
        self.assertNotEqual(result["status"], "completed")

    def test_summary_corrected_once(self):
        self.native.side_effect = [inspect(), msg({"action": "finish"})]
        self.client.invoke.side_effect = [
            msg({}),
            AIMessage(content="非 JSON"),
            msg(
                {
                    "evidence_ids": ["E1"],
                    "hypotheses": "E1 证据有限",
                    "checks": "核对原始记录",
                }
            ),
        ]
        self.run_graph({"request": "回查 PV17"})
        result = self.run_graph(Command(resume={"sections": ["原始样本"]}))["result"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["diagnostic"]["summary_correction"]["retries"], 1)
        self.assertIn("JSON", result["diagnostic"]["summary_correction"]["reason"])
        self.assertIn("PV17", result["explanation"]["facts"])

    def test_summary_failure_retains_facts(self):
        self.native.side_effect = [inspect(), msg({"action": "finish"})]
        bad = msg({"hypotheses": "敏感数据", "checks": "核查", "evidence_ids": ["E9"]})
        self.client.invoke.side_effect = [msg({}), bad, bad]
        self.run_graph({"request": "回查 PV17"})
        state = self.run_graph(Command(resume={"sections": ["原始样本"]}))
        result = state["result"]
        self.assertEqual(result["status"], "explanation_error")
        self.assertIn("PV17", result["explanation"]["facts"])
        self.assertIn("低估", state["messages"][-1].text)
        self.assertEqual(result["diagnostic"]["retries"], 1)
        self.assertIn("不存在的证据编号", result["diagnostic"]["reason"])
        self.assertNotIn("敏感数据", str(result["diagnostic"]))
        self.assertEqual(self.client.invoke.call_count, 3)
        retry = self.client.invoke.call_args.args[0]
        self.assertEqual(retry[-2].text, bad.text)
        self.assertIn("不存在的证据编号", retry[-1].text)

    def test_summary_failure_keeps_decision_failure(self):
        self.native.side_effect = [inspect(), TimeoutError()]
        self.client.invoke.side_effect = [msg({}), TimeoutError("private")]
        self.run_graph({"request": "回查 PV17"})
        result = self.run_graph(Command(resume={"sections": ["原始样本"]}))["result"]
        self.assertEqual(result["status"], "model_error")
        self.assertEqual(result["diagnostic"]["previous"]["node"], "agent")
        self.assertEqual(result["diagnostic"]["retries"], 0)
        self.assertNotIn("private", str(result["diagnostic"]))
        self.assertIn("PV17", result["explanation"]["facts"])

    def test_failed_incomplete_scope(self):
        self.native.side_effect = [inspect(), TimeoutError()]
        result = self.run_graph({"request": "比较 PV17 和其余样本"})["result"]
        self.assertIn("特征对比", result["notice"])
        self.assertIsNone(result["report"])

    def test_sdk_retries_temporary_http_once(self):
        calls = []

        def transport(request):
            calls.append(1)
            return httpx.Response(503, json={"error": {"message": "unavailable"}})

        with patch.dict("os.environ", DEEPSEEK_API_KEY="offline-test"):
            live = create_client()
        client = ChatDeepSeek(
            api_key="offline-test",
            model="test",
            max_retries=live.max_retries,
            http_client=httpx.Client(transport=httpx.MockTransport(transport)),
        )
        result = build_graph(client, checkpointer=InMemorySaver()).invoke(
            {"request": "分析"}, self.cfg
        )["result"]
        self.assertEqual(result["diagnostic"]["category"], "api_request")
        self.assertEqual(len(calls), 2)

    def test_invalid_action_corrects_then_pauses(self):
        self.native.side_effect = [msg({}), inspect(), msg({"action": "finish"})]
        self.client.invoke.side_effect = [
            msg(
                {
                    "action": "clarify",
                    "question": "如何核查？",
                    "options": ["inspect", "compare"],
                }
            ),
            msg({}),
        ]
        q = self.run_graph({"request": "分析"})["__interrupt__"][0].value
        self.assertEqual(len(q["options"]), 2)
        self.assertEqual(
            self.run_graph(Command(resume="回查 PV17"))["__interrupt__"][0].value[
                "kind"
            ],
            "report_confirm",
        )
