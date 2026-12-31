import unittest
from unittest.mock import patch

from langchain.messages import AIMessage, HumanMessage
from langgraph.types import Command

from tests.mock_model import build_graph
from workflow import MAX_STEPS


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.graph = build_graph()
        self.config = {"configurable": {"thread_id": "test"}}
        self.nodes = []

    def run_until_pause_or_end(self, payload, expected_pause=None):
        pause = None
        for event in self.graph.stream(payload, self.config, stream_mode="updates"):
            for name, update in event.items():
                if name == "__interrupt__":
                    pause = update[0].value["kind"]
                else:
                    self.nodes.append(name)
        self.assertEqual(pause, expected_pause)
        snapshot = self.graph.get_state(self.config)
        self.assertEqual(snapshot.next, (pause,) if pause else ())
        return snapshot.values

    def confirm(self, extra=""):
        options = self.graph.get_state(self.config).values["options"]
        selection = {"sections": options, "extra": extra}
        result = self.run_until_pause_or_end(Command(resume=selection))["result"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["report"], selection)
        self.assertEqual(self.nodes.count("report_confirm"), 1)
        self.assertEqual(self.nodes.count("report_plan"), 1)
        return result["observations"]

    def test_direct(self):
        self.run_until_pause_or_end({"request": "误差排名"}, "report_confirm")
        self.assertEqual(len(self.confirm()), 1)
        self.assertEqual(
            self.nodes,
            [
                "load_data",
                "agent",
                "tools",
                "agent",
                "report_plan",
                "report_confirm",
                "finalize",
            ],
        )

    def test_clarify(self):
        self.run_until_pause_or_end({"request": "帮我分析"}, "clarify")
        self.run_until_pause_or_end(Command(resume="查看偏差"), "report_confirm")
        self.assertIn("查看偏差", self.confirm()[0])
        self.assertEqual(self.nodes[2:5], ["clarify", "agent", "tools"])

    def test_extra(self):
        self.run_until_pause_or_end({"request": "误差排名"}, "report_confirm")
        observations = self.confirm("对比历史")
        self.assertEqual(len(observations), 2)
        self.assertIn("误差排名", observations[0])
        self.assertIn("对比历史", observations[1])
        self.assertEqual(self.nodes[-4:], ["agent", "tools", "agent", "finalize"])

    def test_limit(self):
        payload = {"request": "信息不足"}
        for _ in range(MAX_STEPS - 1):
            self.run_until_pause_or_end(payload, "clarify")
            payload = Command(resume="信息不足")
        result = self.run_until_pause_or_end(payload)["result"]
        self.assertEqual(result["status"], "step_limit")
        self.assertEqual(result["agent_steps"], MAX_STEPS)

    def test_multi_tool(self):
        self.run_until_pause_or_end({"request": "多工具分析"}, "report_confirm")
        self.confirm()
        result = self.graph.get_state(self.config).values["result"]
        self.assertEqual((result["agent_steps"], result["tool_calls"]), (3, 2))
        first, second = result["tool_results"]
        self.assertEqual(
            [first["tool_name"], second["tool_name"]], ["mock_analyze", "mock_verify"]
        )
        self.assertTrue(second["data"]["matched"])
        self.assertEqual(self.nodes[1:6], ["agent", "tools", "agent", "tools", "agent"])
        for item in (first, second):
            self.assertEqual(
                set(item), {"tool_name", "task", "status", "data", "evidence", "error"}
            )
            self.assertEqual(item["status"], "success")
            self.assertIsNone(item["error"])

    def test_tool_failure(self):
        state = self.run_until_pause_or_end({"request": "工具失败"})
        result = state["result"]
        self.assertEqual(result["status"], "tool_error")
        self.assertEqual((result["agent_steps"], result["tool_calls"]), (1, 1))
        self.assertEqual(result["tool_results"][0]["error"], "工具执行失败")
        self.assertEqual(state["messages"][-2].status, "error")
        self.assertIn("工具执行失败", state["messages"][-1].text)
        self.assertNotIn("report_plan", self.nodes)

    def test_invalid_tool_data(self):
        result = self.run_until_pause_or_end({"request": "异常返回"})["result"]
        self.assertEqual(result["status"], "tool_error")
        self.assertEqual(result["tool_results"][0]["error"], "工具返回格式异常")

    def test_invalid_selection(self):
        self.run_until_pause_or_end({"request": "排名"}, "report_confirm")
        for raw in [
            "摘要",
            {},
            {"sections": []},
            {"sections": "摘要"},
            {"sections": [" "]},
            {"sections": [1]},
            {"sections": ["误差排名"], "extra": 123},
            {"sections": ["摘要"]},
        ]:
            state = self.run_until_pause_or_end(Command(resume=raw), "report_confirm")
            self.assertIsNone(state["selection"])
            self.assertIn(
                "error", self.graph.get_state(self.config).interrupts[0].value
            )
        result = self.run_until_pause_or_end(
            Command(resume={"sections": [" 误差排名 ", "误差排名"]})
        )["result"]
        self.assertEqual(result["report"], {"sections": ["误差排名"], "extra": ""})
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["agent_steps"], 2)

    def test_empty_input(self):
        self.run_until_pause_or_end({"request": "  "}, "clarify")
        self.run_until_pause_or_end(Command(resume=""), "clarify")
        self.run_until_pause_or_end(Command(resume=123), "clarify")
        self.run_until_pause_or_end(Command(resume="排名"), "report_confirm")
        choice = {"sections": ["误差排名"], "extra": "  "}
        result = self.run_until_pause_or_end(Command(resume=choice))["result"]
        self.assertEqual(result["report"]["extra"], "")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["status"], "completed")

    def test_model_failure(self):
        with patch("tests.mock_model.decide", side_effect=TimeoutError):
            result = self.run_until_pause_or_end({"request": "排名"})["result"]
        self.assertEqual(result["status"], "model_error")
        self.assertEqual(result["tool_calls"], 0)

    def test_limit_before_tool(self):
        self.run_until_pause_or_end({"request": ""}, "clarify")
        for _ in range(MAX_STEPS - 2):
            self.run_until_pause_or_end(Command(resume=""), "clarify")
        state = self.run_until_pause_or_end(Command(resume="排名"))
        self.assertEqual(state["result"]["status"], "step_limit")
        self.assertFalse(any(getattr(m, "tool_calls", []) for m in state["messages"]))

    def test_limit_after_confirmation(self):
        self.run_until_pause_or_end({"request": ""}, "clarify")
        for _ in range(MAX_STEPS - 3):
            self.run_until_pause_or_end(Command(resume=""), "clarify")
        self.run_until_pause_or_end(Command(resume="排名"), "report_confirm")
        choice = {"sections": ["误差排名"], "extra": "对比"}
        result = self.run_until_pause_or_end(Command(resume=choice))["result"]
        self.assertEqual(result["status"], "step_limit")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["agent_steps"], MAX_STEPS)

    def test_same_thread_new_request(self):
        self.run_until_pause_or_end({"request": "任务一"}, "report_confirm")
        self.confirm()
        self.nodes.clear()
        state = self.run_until_pause_or_end({"request": "任务二"}, "report_confirm")
        self.assertIsNone(state["result"])
        self.assertIsNone(state["selection"])
        observations = self.confirm()
        self.assertEqual(len(observations), 1)
        self.assertIn("任务二", observations[0])

    def test_chat_and_request_on_same_thread(self):
        self.run_until_pause_or_end({"request": "任务一"}, "report_confirm")
        self.confirm()
        self.nodes.clear()
        state = self.run_until_pause_or_end(
            {"messages": [HumanMessage(content="回查 PV17")]}, "report_confirm"
        )
        self.assertEqual(state["request"], "回查 PV17")
        self.assertEqual(len(self.confirm()), 1)
        self.nodes.clear()
        state = self.run_until_pause_or_end({"request": "误差排名"}, "report_confirm")
        self.assertEqual(state["request"], "误差排名")
        self.assertEqual(len(self.confirm()), 1)

    def test_studio_resume_and_report(self):
        self.run_until_pause_or_end(
            {"messages": [{"role": "user", "content": "帮我分析"}]}, "clarify"
        )
        self.run_until_pause_or_end(Command(resume="回查 PV17"), "report_confirm")
        state = self.run_until_pause_or_end(
            Command(resume='{"sections":["原始样本"],"extra":"回查 PV04"}')
        )
        result = state["result"]
        self.assertEqual(result["report"]["extra"], "回查 PV04")
        self.assertEqual(
            [t["tool_name"] for t in result["tool_results"]], ["inspect_samples"] * 2
        )
        self.assertIsInstance(state["messages"][-1], AIMessage)

    def test_invalid_model_decision(self):
        with patch(
            "tests.mock_model.decide", return_value=("tools", AIMessage(content=""))
        ):
            state = self.run_until_pause_or_end({"request": "排名"})
        self.assertEqual(state["result"]["status"], "model_error")
        self.assertNotIn("tools", self.nodes)

    def test_extra_failure_preserves_results(self):
        self.run_until_pause_or_end({"request": "多工具分析"}, "report_confirm")
        choice = {"sections": ["工具记录"], "extra": "工具失败"}
        state = self.run_until_pause_or_end(Command(resume=choice))
        result = state["result"]
        self.assertEqual(result["status"], "tool_error")
        self.assertEqual(result["report"], choice)
        self.assertEqual(
            [item["status"] for item in result["tool_results"]],
            ["success", "success", "error"],
        )
        self.assertEqual(self.nodes.count("report_confirm"), 1)
