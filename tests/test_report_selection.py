"""报告确认的自然语言选择与中断恢复回归，使用离线模型响应。"""

import json
import unittest
from unittest.mock import Mock

from langchain.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from llm_model import DeepSeekAgent
from report_selection import parse_report_selection
from tests.mock_model import call
from workflow import BUSINESS_TOOLS, build_graph

OPTIONS = ["误差排名", "原始样本", "特征对比", "进一步核查建议"]
DEFAULT = OPTIONS[:3]


def reply(**data):
    return AIMessage(content=json.dumps(data, ensure_ascii=False))


def intent(mode="recommended", keep=(), remove=(), extra=""):
    return reply(mode=mode, keep=list(keep), remove=list(remove), extra=extra)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(model_name="offline")
        self.agent = DeepSeekAgent(self.client, BUSINESS_TOOLS)

    def parse(self, text, response):
        self.client.invoke.return_value = response
        return parse_report_selection(text, OPTIONS, DEFAULT, self.agent)

    def test_recommended(self):
        result = self.parse("按推荐的内容生成报告。", intent())
        self.assertEqual(result, {"sections": DEFAULT, "extra": ""})
        context = json.loads(self.client.invoke.call_args.args[0][-1].text)
        self.assertEqual(context["推荐栏目"], DEFAULT)
        self.assertEqual(context["可选栏目"], OPTIONS)

    def test_delete(self):
        result = self.parse(
            "不要特征对比，其他按照推荐的内容生成。", intent(remove=["特征对比"])
        )
        self.assertEqual(result["sections"], DEFAULT[:2])

    def test_extra(self):
        extra = "增加实际值与预测值的对比图"
        result = self.parse(
            "按照推荐内容生成，另外" + extra + "。", intent(extra=extra)
        )
        self.assertEqual(result, {"sections": DEFAULT, "extra": extra})

    def test_combined_edits(self):
        extra = "增加预测误差分布图"
        result = self.parse(
            "保留误差排名和原始样本，删除特征对比，" + extra + "。",
            intent("only", DEFAULT[:2], ["特征对比"], extra),
        )
        self.assertEqual(result, {"sections": DEFAULT[:2], "extra": extra})

    def test_negation(self):
        result = self.parse("不要删除原始样本", intent(keep=["原始样本"]))
        self.assertIn("原始样本", result["sections"])
        with self.assertRaises(ValueError):
            self.parse("不要删除原始样本", intent(remove=["原始样本"]))
        result = self.parse(
            "特征对比不需要，原始样本保留",
            intent(keep=["原始样本"], remove=["特征对比"]),
        )
        self.assertNotIn("特征对比", result["sections"])
        self.assertIn("原始样本", result["sections"])

    def test_confirmation(self):
        for text in ("确认。", '"确认。"'):
            with self.subTest(text=text):
                self.assertEqual(self.parse(text, intent())["sections"], DEFAULT)

    def test_legacy_json(self):
        for raw in (
            {"sections": ["误差排名"], "extra": "回查 A"},
            '{"sections":["误差排名"],"extra":"回查 A"}',
        ):
            self.assertEqual(
                parse_report_selection(raw, OPTIONS, DEFAULT, self.agent),
                {"sections": ["误差排名"], "extra": "回查 A"},
            )
        self.client.invoke.assert_not_called()

    def test_invalid_section(self):
        with self.assertRaises(ValueError):
            self.parse("加入其他栏目", intent(keep=["自创栏目"]))
        with self.assertRaises(ValueError):
            parse_report_selection(
                {"sections": ["自创栏目"]}, OPTIONS, DEFAULT, self.agent
            )

    def test_ambiguous_or_conflicting(self):
        for text, response in [
            ("随便吧", intent()),
            ("删掉那个", intent("clarify")),
            (
                "保留原始样本又删除原始样本",
                intent(keep=["原始样本"], remove=["原始样本"]),
            ),
            ("不要特征对比", intent()),
            ("只保留误差排名", intent("only")),
            ("不确认", intent()),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text, response)

    def test_model_failure_and_unverified_extra(self):
        for bad in (
            AIMessage(content="invalid"),
            reply(mode="recommended"),
            intent(extra="增加编造内容"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse("按推荐生成，另外增加分布图", bad)
        self.client.invoke.side_effect = TimeoutError("secret")
        with self.assertRaises(ValueError) as error:
            self.parse("确认", intent())
        self.assertNotIn("secret", str(error.exception))

    def test_new_supported_section(self):
        result = self.parse(
            "按推荐，增加进一步核查建议", intent(keep=["进一步核查建议"])
        )
        self.assertEqual(result["sections"], OPTIONS)
        self.assertEqual(result["extra"], "")


class ReportInterruptTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(model_name="offline")
        self.decisions = self.client.bind_tools.return_value.invoke
        self.cfg = {"configurable": {"thread_id": "report"}}
        self.graph = build_graph(self.client, checkpointer=InMemorySaver())
        self.summary = reply(
            hypotheses="证据有限", checks="复核数据", evidence_ids=["E1"]
        )

    def run_graph(self, value):
        return self.graph.invoke(value, self.cfg)

    def start(self, dataset="simulated_pv.csv", sid="PV17"):
        self.decisions.side_effect = [
            call("inspect_samples", "回查", sample_ids=[sid])[1],
            reply(action="finish"),
        ]
        self.client.invoke.side_effect = [
            reply(
                options=["原始样本", "原始行与误差核验", "误差排名"],
                recommended=["原始样本"],
            ),
            intent(),
            self.summary,
        ]
        return self.run_graph({"dataset": dataset, "request": "只回查 " + sid})[
            "__interrupt__"
        ][0].value

    def test_different_datasets_dynamic_notice(self):
        for dataset, sid, target in [
            ("simulated_pv.csv", "PV17", "光伏输出功率"),
            ("simulated_gdp.csv", "2022-Q2", "GDP 同比增速"),
        ]:
            with self.subTest(dataset=dataset):
                prompt = self.start(dataset, sid)
                self.assertIn(target, prompt["notice"])
                self.assertIn("1 条", prompt["notice"])
                self.assertNotIn("误差排名", prompt["options"])
                self.assertNotIn("特征对比", prompt["notice"])
                self.assertIn("确认", prompt["hint"])
                result = self.run_graph(Command(resume="确认。"))["result"]
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["report"]["sections"], ["原始样本"])

    def test_retry_keeps_checkpoint(self):
        self.start()
        self.client.invoke.side_effect = [
            TimeoutError("secret"),
            intent("clarify"),
            intent(),
            self.summary,
        ]
        for text in ("确认。", "随便"):
            state = self.run_graph(Command(resume=text))
            prompt = state["__interrupt__"][0].value
            self.assertEqual(prompt["kind"], "report_confirm")
            self.assertIn("error", prompt)
            self.assertNotIn("secret", str(prompt))
            self.assertIsNone(state["selection"])
        result = self.run_graph(Command(resume="按推荐的内容生成报告。"))["result"]
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(self.decisions.call_count, 2)
        self.assertEqual(result["report"], {"sections": ["原始样本"], "extra": ""})

    def test_studio_scalar_and_chart_request(self):
        self.graph = build_graph(self.client, checkpointer=InMemorySaver(), studio=True)
        prompt = self.start()
        self.assertIsInstance(prompt, str)
        self.assertIn("推荐栏目", prompt)
        self.assertNotIn("recommended", prompt)
        self.assertNotIn("sections", prompt)
        extra = "增加实际值与预测值的对比图"
        self.client.invoke.side_effect = [intent(extra=extra), self.summary]
        state = self.run_graph(Command(resume="按推荐内容生成，另外" + extra + "。"))
        self.assertEqual(state["result"]["report"]["extra"], extra)
        self.assertIn("无法绘制图表", state["messages"][-1].text)
        self.assertEqual(state["result"]["tool_calls"], 1)
        self.assertEqual(self.decisions.call_count, 2)

    def test_natural_extra_returns_to_agent(self):
        self.start()
        self.decisions.side_effect = [
            call("inspect_samples", "回查", sample_ids=["PV01"])[1],
            reply(action="finish"),
        ]
        self.client.invoke.side_effect = [intent(extra="再回查 PV01"), self.summary]
        state = self.run_graph(Command(resume="确认，另外再回查 PV01。"))
        self.assertEqual(state["result"]["tool_calls"], 2)
        self.assertEqual(state["result"]["report"]["extra"], "再回查 PV01")
        self.assertIn("PV01", state["messages"][-1].text)

    def test_deleted_section_not_displayed(self):
        self.decisions.side_effect = [
            call("inspect_samples", "回查", sample_ids=["PV17"])[1],
            call("compare_groups", "对比", sample_ids=["PV17"])[1],
            reply(action="finish"),
        ]
        self.client.invoke.side_effect = [
            reply(
                options=["原始样本", "特征对比"], recommended=["原始样本", "特征对比"]
            ),
            intent(remove=["特征对比"]),
            self.summary,
        ]
        self.run_graph({"request": "回查 PV17 和其余样本对比"})
        state = self.run_graph(Command(resume="不要特征对比，其他按推荐。"))
        self.assertEqual(state["selection"], {"sections": ["原始样本"], "extra": ""})
        self.assertNotIn("特征对比", state["messages"][-1].text)
        self.assertIn("特征对比", state["result"]["explanation"]["facts"])
        self.assertEqual(state["result"]["tool_calls"], 2)
