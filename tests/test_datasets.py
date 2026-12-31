import csv
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from langgraph.types import Command

from analysis_tools import DATA_DIR, DatasetSpec, load_samples
from tests.mock_model import build_graph

CASES = [
    ("simulated_pv.csv", "sample_id", "actual_kw", "predicted_kw", "kW", "kW"),
    ("simulated_gdp.csv", "季度", "实际增速", "预测增速", "%", "个百分点"),
    ("simulated_bikes.csv", "时段", "实际租借", "预估租借", "次", "次"),
    ("simulated_retail.csv", "周次", "销量", "预测销量", "件", "件"),
]


def config(name):
    return {"configurable": {"thread_id": name}}


def finish(graph, cfg, sections):
    return graph.invoke(Command(resume={"sections": sections}), cfg)["result"]


class DatasetTests(unittest.TestCase):
    def test_independent_csv_calculations(self):
        graph = build_graph()
        for filename, id_col, actual, predicted, unit, error_unit in CASES:
            with self.subTest(dataset=filename):
                with (DATA_DIR / filename).open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))

                def error(row, predicted=predicted, actual=actual):
                    return Decimal(row[predicted]) - Decimal(row[actual])

                expected = sorted(rows, key=lambda r: abs(error(r)), reverse=True)[:5]
                cfg = config(filename)
                snapshot = graph.invoke({"dataset": filename, "request": "Top 5"}, cfg)
                self.assertEqual(snapshot["dataset_meta"]["rows"], len(rows))
                self.assertEqual(snapshot["dataset_meta"]["fields"], list(rows[0]))
                self.assertEqual(snapshot["dataset_meta"]["value_unit"], unit)
                self.assertEqual(snapshot["dataset_meta"]["error_unit"], error_unit)
                result = finish(graph, cfg, ["特征对比", "误差排名", "原始样本"])
                self.assertEqual(result["status"], "completed")
                ranking, lookup, comparison = [
                    r["data"] for r in result["tool_results"]
                ]
                facts = result["explanation"]["facts"]
                self.assertLess(facts.index("特征对比"), facts.index("误差排名"))
                for item, row, sample in zip(
                    ranking["ranking"], expected, lookup["samples"], strict=True
                ):
                    self.assertEqual(item["sample_id"], row[id_col])
                    self.assertEqual(item["error"], float(error(row)))
                    self.assertEqual(item["abs_error"], float(abs(error(row))))
                    self.assertEqual(sample["raw"], row)
                    for key, value in sample["features"].items():
                        if row[key] == "":
                            self.assertIsNone(value)
                        elif isinstance(value, float):
                            self.assertEqual(value, float(row[key]))
                        else:
                            self.assertEqual(value, row[key])
                    self.assertEqual(sample["csv_line"], rows.index(row) + 2)
                    self.assertEqual(lookup["error"][row[id_col]], float(error(row)))
                    self.assertIn(f"{float(error(row))}{error_unit}", facts)
                numeric = set()
                for key in set(rows[0]) - {id_col, actual, predicted}:
                    try:
                        a, b = [
                            [Decimal(r[key]) for r in group if r[key]]
                            for group in (
                                expected,
                                [r for r in rows if r not in expected],
                            )
                        ]
                    except ArithmeticError:
                        continue
                    numeric.add(key)
                    x, y = sum(a) / len(a), sum(b) / len(b)
                    self.assertEqual(
                        comparison["features"][key],
                        {
                            "selected_count": len(a),
                            "other_count": len(b),
                            "selected_mean": round(float(x), 3),
                            "other_mean": round(float(y), 3),
                            "difference": round(float(x - y), 3),
                        },
                    )
                self.assertEqual(set(comparison["features"]), numeric)
                sid = rows[0][id_col]
                graph.invoke({"request": f"回查 {sid}"}, cfg)
                lookup = finish(graph, cfg, ["原始样本"])["tool_results"]
                self.assertEqual(len(lookup), 1)
                self.assertEqual(lookup[0]["data"]["samples"][0]["raw"], rows[0])

    def test_thread_isolation_and_snapshot(self):
        graph = build_graph()

        def start(case):
            filename = case[0]
            return graph.invoke(
                {"dataset": filename, "request": "帮我分析"}, config(filename)
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            snapshots = list(pool.map(start, CASES))
        with patch(
            "workflow.load_samples", side_effect=AssertionError("恢复时重复读取")
        ):
            for case, snapshot in zip(CASES, snapshots, strict=True):
                filename = case[0]
                cfg = config(filename)
                self.assertEqual(snapshot["dataset"], filename)
                sid = snapshot["data"][0]["sample_id"]
                graph.invoke(Command(resume=f"回查 {sid}"), cfg)
                result = finish(graph, cfg, ["原始样本"])
                self.assertEqual(result["dataset"]["filename"], filename)
                self.assertEqual(
                    result["tool_results"][0]["data"]["samples"], snapshot["data"][:1]
                )
        state = graph.invoke(
            {"dataset": "simulated_retail.csv", "request": "Top 3"}, config(CASES[0][0])
        )
        self.assertEqual(state["dataset_meta"]["value_unit"], "件")

    def test_injection_and_missing_comparisons(self):
        rows = load_samples("simulated_gdp.csv")[:2]
        for row in rows:
            row["features"] = {"标签": "普通", "缺失": None}
        graph = build_graph(samples=rows)
        cfg = config("injected")
        state = graph.invoke({"request": "Top 1"}, cfg)
        self.assertEqual(state["dataset_meta"]["rows"], 2)
        self.assertIsNot(state["data"][0]["features"], rows[0]["features"])
        result = finish(graph, cfg, ["特征对比"])
        self.assertIn("证据不足", result["explanation"]["facts"])
        self.assertEqual(result["tool_results"][-1]["data"]["features"], {})

    def test_custom_spec_and_invalid_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            data = base / "data"
            data.mkdir()
            path = data / "custom.csv"
            spec = DatasetSpec(
                "custom.csv", id_col="标识", actual_col="a", predicted_col="b"
            )
            with patch("analysis_tools.DATA_DIR", data):
                path.write_text(
                    '标识,a,b,描述,金额\n甲-1,3,3,"第一行\n第二行",\n乙,4,5,正常,6\n'
                )
                rows = load_samples(spec)
                self.assertEqual(rows[1]["csv_line"], 4)
                self.assertIsNone(rows[0]["features"]["金额"])
                self.assertEqual(rows[0]["raw"]["金额"], "")
                for line in (" ,1,2", "甲,NaN,2", "甲,2,inf", "甲,1,2\n甲,2,3"):
                    path.write_text("标识,a,b\n" + line)
                    with self.assertRaises(ValueError):
                        load_samples(spec)
                (data / "link.csv").symlink_to(base / "outside.csv")
                (base / "outside.csv").write_text("sample_id,actual,predicted\nx,1,2\n")
                for name in (
                    "../outside.csv",
                    str(base / "outside.csv"),
                    "link.csv",
                    "data/custom.csv",
                ):
                    with self.assertRaises(ValueError):
                        load_samples(DatasetSpec(name))

    def test_pair_and_extra_lookup(self):
        graph = build_graph()
        cfg = config("pair")
        graph.invoke(
            {"dataset": "simulated_bikes.csv", "request": "回查 08:00、09:00 比较"}, cfg
        )
        result = finish(graph, cfg, ["样本差值"])
        self.assertIn("08:00 减 09:00", result["explanation"]["facts"])
        self.assertIn("气温 -1.0°C", result["explanation"]["facts"])
        graph.invoke({"request": "回查 08:00"}, cfg)
        result = graph.invoke(
            Command(resume={"sections": ["原始样本"], "extra": "回查 19:00"}), cfg
        )["result"]
        self.assertIn("19:00", result["explanation"]["facts"])
        self.assertIn("一致", result["explanation"]["facts"])
