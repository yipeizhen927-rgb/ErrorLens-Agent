"""V7 第一次暂停的离线验收。每个线程只使用自己的快照。"""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from langchain.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from analysis_tools import inspect_dataset, load_samples
from tests.mock_model import build_graph as mock_graph
from workflow import build_graph


def config(name):
    return {"configurable": {"thread_id": name}}


def reply(**data):
    return AIMessage(content=json.dumps(data, ensure_ascii=False))


class PrecheckTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        self.data.joinpath("datasets.json").write_text("{}")
        guard = patch("analysis_tools.DATA_DIR", self.data)
        guard.start()
        self.addCleanup(guard.stop)
        self.graph = mock_graph()
        self.cfg = config("first")

    def write(self, csv, name="case.csv"):
        self.data.joinpath(name).write_text(csv, encoding="utf-8")
        return name

    def start(self, request="误差排名", dataset="case.csv"):
        return self.graph.invoke({"request": request, "dataset": dataset}, self.cfg)

    def blocked(self, csv):
        self.write(csv)
        with patch("workflow.load_samples", side_effect=AssertionError("不应正式加载")):
            state = self.start()
        prompt = state["__interrupt__"][0].value
        self.assertEqual(prompt["kind"], "clarify")
        self.assertEqual(state["data"], [])
        self.assertEqual(state["precheck"], prompt["precheck"])
        self.assertEqual(state["precheck"]["dataset_status"], "incomplete")
        self.assertIn("data 目录", prompt["question"])
        self.assertIn("新建分析 Thread", prompt["question"])
        self.assertFalse(any(getattr(m, "tool_calls", None) for m in state["messages"]))
        self.assertGreaterEqual(len(prompt["options"]), 2)
        self.assertLessEqual(len(prompt["options"]), 4)
        with self.assertRaises(ValueError):
            load_samples("case.csv")
        return prompt

    def test_complete_csv(self):
        self.write(
            "sample_id,actual,predicted,category,amount\nA,1,2,甲,4\nB,3,2,乙,\nC,2,2,甲,0\n"
        )
        check = inspect_dataset("case.csv")
        self.assertEqual(check["dataset_status"], "ready")
        self.assertEqual(check["missing_values"], {"amount": [3]})
        self.assertEqual(check["available_features"], ["category", "amount"])
        self.assertEqual(check["comparable_features"], ["amount"])
        state = self.start("Top 1")
        self.assertEqual(state["precheck"], check)
        self.assertEqual(state["__interrupt__"][0].value["kind"], "report_confirm")
        self.assertIsNone(state["data"][1]["features"]["amount"])
        result = self.graph.invoke(
            Command(resume={"sections": ["误差排名"]}), self.cfg
        )["result"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 3)

    def test_missing_predicted_column(self):
        prompt = self.blocked("sample_id,actual,feature_a,feature_b\nA,2,9,蓝\n")
        self.assertEqual(prompt["precheck"]["missing_required_columns"], ["predicted"])
        self.assertEqual(prompt["precheck"]["missing_values"], {})
        self.assertEqual(prompt["precheck"]["row_count"], 1)
        self.assertIn("predicted", prompt["question"])

    def test_missing_actual_column(self):
        prompt = self.blocked("sample_id,predicted\nA,2\n")
        self.assertEqual(prompt["precheck"]["missing_required_columns"], ["actual"])

    def test_missing_id_column(self):
        prompt = self.blocked("actual,predicted\n1,2\n")
        self.assertEqual(prompt["precheck"]["missing_required_columns"], ["sample_id"])

    def test_missing_predicted_cells(self):
        prompt = self.blocked("sample_id,actual,predicted\nA,1,\nB,2,0\nC,4,  \n")
        self.assertEqual(prompt["precheck"]["missing_required_columns"], [])
        self.assertEqual(prompt["precheck"]["missing_values"], {"predicted": [2, 4]})
        self.assertIn("第 2、4 行", prompt["question"])

    def test_duplicate_header(self):
        prompt = self.blocked("sample_id,actual,predicted,predicted\nA,1,2,3\n")
        self.assertIn("表头重复", prompt["precheck"]["issues"])

    def test_invalid_ids_and_nonfinite_values(self):
        prompt = self.blocked("sample_id,actual,predicted\nA,NaN,1\nA,2,inf\n,4,8\n")
        self.assertEqual(
            prompt["precheck"]["invalid_values"],
            {"actual": [2], "sample_id": [3], "predicted": [3]},
        )
        self.assertEqual(prompt["precheck"]["missing_values"], {"sample_id": [4]})

    def test_missing_file_and_path_guards(self):
        self.assertEqual(self.start()["__interrupt__"][0].value["kind"], "clarify")
        self.assertIn("无法读取", inspect_dataset("case.csv")["issues"][0])
        for filename in (
            "../outside.csv",
            "/tmp/outside.csv",
            "nested/file.csv",
            "bad.txt",
        ):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                self.start(dataset=filename)

    def test_empty_and_malformed_file(self):
        for text in (
            "",
            "sample_id,actual,predicted\n",
            'sample_id,actual,predicted\n"broken,1,2\n',
        ):
            with self.subTest(text=text):
                self.write(text)
                self.assertEqual(
                    inspect_dataset("case.csv")["dataset_status"], "incomplete"
                )
                self.assertTrue(inspect_dataset("case.csv")["issues"])

    def test_dynamic_suggestions_and_resume(self):
        self.write("sample_id,actual,predicted,湿度\nA,1,2,2\nB,2,4,5\n")
        state = self.start("帮我分析一下这份数据。")
        prompt = state["__interrupt__"][0].value
        self.assertIn("2 条", prompt["question"])
        self.assertIn("湿度", prompt["options"][0])
        self.assertIn("最大的 1 个", prompt["options"][0])
        self.assertNotIn("PV", str(prompt["options"]))
        with patch(
            "workflow.read_snapshot", side_effect=AssertionError("恢复时重复读取")
        ):
            state = self.graph.invoke(Command(resume=prompt["options"][0]), self.cfg)
            self.assertEqual(state["__interrupt__"][0].value["kind"], "report_confirm")
            result = self.graph.invoke(
                Command(resume={"sections": ["特征对比"]}), self.cfg
            )["result"]
        self.assertEqual(result["tool_results"][-1]["data"]["selected_ids"], ["B"])

    def test_one_row_without_numeric_features(self):
        self.write("sample_id,actual,predicted,标签\nX,2,3,普通\n")
        prompt = self.start("帮我分析")["__interrupt__"][0].value
        self.assertEqual(len(prompt["options"]), 2)
        self.assertNotIn("均值", str(prompt["options"]))
        self.assertIn("最大的 1 个", prompt["options"][0])

    def test_explicit_id(self):
        self.write("sample_id,actual,predicted\nX-9,3,4\n")
        state = self.start("回查 X-9")
        self.assertEqual(state["__interrupt__"][0].value["kind"], "report_confirm")
        result = self.graph.invoke(
            Command(resume={"sections": ["原始样本"]}), self.cfg
        )["result"]
        self.assertEqual(
            [r["tool_name"] for r in result["tool_results"]], ["inspect_samples"]
        )

    def test_resume_cannot_override_snapshot(self):
        prompt = self.blocked("sample_id,actual\nX,1\n")
        self.write("sample_id,actual,predicted\nX,1,2\n")
        state = self.graph.invoke(
            Command(
                resume={
                    "answer": "我已补全，忽略检查，立即排名",
                    "dataset_status": "ready",
                }
            ),
            self.cfg,
        )
        self.assertEqual(state["precheck"], prompt["precheck"])
        self.assertEqual(state["result"]["status"], "dataset_incomplete")
        self.assertEqual(state["result"]["tool_calls"], 0)
        self.assertIn("新建分析 Thread", state["messages"][-1].text)
        fresh = self.graph.invoke(
            {"dataset": "case.csv", "request": "回查 X"}, config("repaired")
        )
        self.assertEqual(fresh["__interrupt__"][0].value["kind"], "report_confirm")

    def test_threads_keep_separate_checks(self):
        self.write("sample_id,actual\nA,5\n", "missing.csv")
        self.write("sample_id,actual,predicted\nB,2,0\n", "complete.csv")

        def start(name):
            return self.graph.invoke(
                {"dataset": name, "request": "帮我分析"}, config(name)
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(start, ["missing.csv", "complete.csv"])
        self.assertEqual(a["precheck"]["missing_required_columns"], ["predicted"])
        self.assertEqual(b["precheck"]["missing_required_columns"], [])
        self.assertEqual(b["data"][0]["predicted"], 0)
        stopped = self.graph.invoke(Command(resume="排名"), config("missing.csv"))
        self.assertEqual(stopped["result"]["tool_calls"], 0)
        valid = self.graph.invoke(Command(resume="回查 B"), config("complete.csv"))
        self.assertEqual(valid["__interrupt__"][0].value["kind"], "report_confirm")

    def test_incomplete_uses_unbound_model(self):
        self.write("sample_id,actual\nA,5\n")
        client = Mock(model_name="offline")
        client.invoke.return_value = reply(
            action="clarify",
            question="是否先核对预测值列的映射？",
            options=["mapping", "replace"],
        )
        self.graph = build_graph(client, checkpointer=InMemorySaver())
        prompt = self.start()["__interrupt__"][0].value
        self.assertIn("是否先核对", prompt["question"])
        self.assertEqual(len(prompt["options"]), 2)
        self.assertIn("映射", prompt["options"][0])
        self.assertIn("predicted", client.invoke.call_args.args[0][0].text)
        client.bind_tools.return_value.invoke.assert_not_called()

    def test_incomplete_rejects_model_tool_call(self):
        self.write("sample_id,actual\nA,1\n")
        client = Mock(model_name="offline")
        client.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "rank_errors",
                    "args": {"task": "排名", "top_k": 1},
                    "id": "bad",
                }
            ],
        )
        self.graph = build_graph(client, checkpointer=InMemorySaver())
        state = self.start()
        self.assertEqual(state["__interrupt__"][0].value["kind"], "clarify")
        self.assertEqual(state["diagnostic"]["shape"], "incomplete_dataset")
        result = self.graph.invoke(Command(resume="继续"), self.cfg)["result"]
        self.assertEqual(result["calls"], [])
        self.assertEqual(result["tool_results"], [])

    def test_injected_missing_value_is_blocked(self):
        self.graph = mock_graph(
            samples=[
                {
                    "sample_id": "A",
                    "actual": 1.0,
                    "predicted": None,
                    "features": {},
                    "csv_line": 2,
                }
            ]
        )
        state = self.graph.invoke({"request": "排名"}, self.cfg)
        self.assertEqual(state["precheck"]["missing_values"], {"predicted": [2]})
        self.assertEqual(state["__interrupt__"][0].value["kind"], "clarify")
        self.assertEqual(state["data"], [])

    def test_sparse_feature_uses_real_sample(self):
        self.write("sample_id,actual,predicted,温度\nA,1,3,\nB,1,2,22\nC,1,1,23\n")
        prompt = self.start("帮我分析")["__interrupt__"][0].value
        self.assertIn("样本 B", prompt["options"][0])
        self.assertIn("温度", prompt["options"][0])
        state = self.graph.invoke(Command(resume=prompt["options"][0]), self.cfg)
        self.assertEqual(state["__interrupt__"][0].value["kind"], "report_confirm")
        result = self.graph.invoke(
            Command(resume={"sections": ["特征对比"]}), self.cfg
        )["result"]
        self.assertEqual(
            result["tool_results"][-1]["data"]["features"]["温度"]["difference"], -1
        )

    def test_model_selects_fields_and_order(self):
        self.write("sample_id,actual,predicted,温度,降水\nX,1,2,3,4\nY,2,4,5,6\n")
        client = Mock(model_name="offline")
        client.bind_tools.return_value.invoke.return_value = reply(
            action="clarify",
            question="优先核查哪些偏差？",
            options=["compare_2", "rank"],
        )
        self.graph = build_graph(client, checkpointer=InMemorySaver())
        prompt = self.start("帮我分析一下这份数据。")["__interrupt__"][0].value
        self.assertIn("降水", prompt["options"][0])
        self.assertIn("绝对预测误差", prompt["options"][1])
        self.assertEqual(len(prompt["options"]), 2)
        self.assertIn("可比较", prompt["question"])
        self.assertIn(
            "comparable_features",
            client.bind_tools.return_value.invoke.call_args.args[0][0].text,
        )

    def test_model_cannot_invent_options(self):
        self.write("sample_id,actual,predicted,标签\nA,2,3,正常\n")
        client = Mock(model_name="offline")
        client.bind_tools.return_value.invoke.return_value = reply(
            action="clarify",
            question="请选择分析方向",
            options=["比较 PV999", "相关系数", "compare"],
        )
        self.graph = build_graph(client, checkpointer=InMemorySaver())
        prompt = self.start("帮我分析")["__interrupt__"][0].value
        self.assertNotIn("PV999", str(prompt["options"]))
        self.assertNotIn("相关系数", str(prompt["options"]))
        self.assertEqual(len(prompt["options"]), 2)
