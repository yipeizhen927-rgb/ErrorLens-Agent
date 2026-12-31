import csv
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.types import Command

from analysis_tools import SOURCE, load_samples
from tests.mock_model import build_graph


def analyze(request):
    graph = build_graph()
    config = {"configurable": {"thread_id": "pv-test"}}
    graph.invoke({"request": request}, config)
    pending = graph.get_state(config)
    if pending.next:
        choice = {"sections": pending.values["options"]}
        graph.invoke(Command(resume=choice), config)
    return graph.get_state(config).values["result"]


class AnalysisTests(unittest.TestCase):
    def test_rank_and_flow(self):
        result = analyze("核对误差最大的3个样本")
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["agent_steps"], result["tool_calls"]), (4, 3))
        tools = result["tool_results"]
        self.assertEqual(
            [t["tool_name"] for t in tools],
            ["rank_errors", "inspect_samples", "compare_groups"],
        )
        ranked = tools[0]["data"]["ranking"]
        self.assertEqual([r["error"] for r in ranked], [33.5, 25.8, -18.5])
        self.assertEqual([r["abs_error"] for r in ranked], [33.5, 25.8, 18.5])
        ids = [r["sample_id"] for r in ranked]
        self.assertEqual(ids, ["PV04", "PV11", "PV17"])
        self.assertEqual([r["sample_id"] for r in tools[1]["data"]["samples"]], ids)
        self.assertEqual(tools[2]["data"]["selected_ids"], ids)

    def test_inspect_matches_csv(self):
        receipt = analyze("回查 PV17、PV04")["tool_results"][0]
        with (Path(__file__).resolve().parents[1] / SOURCE).open(encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
        samples = receipt["data"]["samples"]
        self.assertEqual([r["csv_line"] for r in samples], [18, 5])
        for row, ref in zip(samples, receipt["evidence"], strict=True):
            original = raw[row["csv_line"] - 2]
            self.assertEqual(row["sample_id"], original["sample_id"])
            self.assertEqual(ref, f"{SOURCE}:{row['csv_line']} {row['sample_id']}")
            for key, val in original.items():
                if key != "sample_id":
                    field = {"actual_kw": "actual", "predicted_kw": "predicted"}.get(
                        key
                    )
                    self.assertEqual(
                        row[field] if field else row["features"][key], float(val)
                    )
            self.assertEqual(row["raw"], original)

    def test_comparison(self):
        tool = analyze("Top 3")["tool_results"][-1]
        groups = tool["data"]
        self.assertEqual(len(set(tool["evidence"])), 20)
        self.assertEqual(len(groups["other_ids"]), 17)
        self.assertFalse(set(groups["selected_ids"]) & set(groups["other_ids"]))
        self.assertEqual(
            groups["features"]["shade_pct"],
            {
                "selected_mean": 30.333,
                "other_mean": 2.294,
                "difference": 28.039,
                "selected_count": 3,
                "other_count": 17,
            },
        )
        self.assertEqual(groups["features"]["irradiance_w_m2"]["difference"], 100.392)
        self.assertEqual(groups["features"]["module_temp_c"]["difference"], 2.02)

    def test_changed_data_and_ties(self):
        rows = load_samples()[:3]
        for row, pred, shade in zip(rows, [0.9, 1.1, 1.0], [4, 6, 8], strict=True):
            row.update(actual=1.0, predicted=pred)
            row["features"]["shade_pct"] = shade
        with patch("workflow.load_samples", return_value=rows):
            receipts = analyze("查看前2名")["tool_results"]
        self.assertEqual(receipts[-1]["data"]["selected_ids"], ["PV01", "PV02"])
        self.assertEqual(
            receipts[-1]["data"]["features"]["shade_pct"]["difference"], -3
        )

    def test_all_rows_without_control(self):
        result = analyze("Top 20")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(len(result["tool_results"][1]["data"]["samples"]), 20)

    def test_invalid_inputs(self):
        for prompt in ("Top 0", "Top 21", "回查 PV99", "回查 PV04 PV04"):
            with self.subTest(prompt=prompt):
                result = analyze(prompt)
                self.assertEqual(result["status"], "tool_error")
                self.assertTrue(result["tool_results"][0]["error"])
