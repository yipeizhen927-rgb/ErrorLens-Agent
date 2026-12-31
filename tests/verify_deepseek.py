"""手动运行的真实 API 验收。不会被 unittest 自动执行，会产生 API 费用。"""

import csv
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from workflow import build_graph

CASES = [
    ("帮我找出预测误差最大的三个样本，并核对原因。", "", ""),
    ("直接回查 PV17 的原始数据。", "", ""),
    ("对比 PV04 和 PV11 与其他样本的特征差异。", "", ""),
    (
        "帮我分析一下这份数据。",
        "找出误差最大的5个样本，回查这5个样本的原始特征，将这5个样本作为一组与其余样本比较并分析原因。",
        "",
    ),
    (
        "只找出预测误差最大的两个样本。",
        "",
        "再回查这两个样本，比较它们与其余样本的特征差异，核对可能的原因。",
    ),
]


def verify(index, dataset="simulated_pv.csv"):
    request, clarification, extra = CASES[index - 1]
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": uuid4().hex}}
    payload = {"request": request, "dataset": dataset}
    while True:
        snapshot = graph.invoke(payload, config)
        if not snapshot.get("__interrupt__"):
            break
        prompt = snapshot["__interrupt__"][0].value
        if prompt["kind"] == "clarify":
            if not clarification:
                raise ValueError(prompt["question"])
            reply = clarification
            clarification = ""
        else:
            reply = {
                "sections": prompt["recommended"],
                "extra": extra,
            }
        payload = Command(resume=reply)
    result = snapshot["result"]
    if result["status"] != "completed" or not result["explanation"]:
        raise RuntimeError(f"验收 {index} 失败，状态为 {result['status']}")
    print(
        dataset,
        index,
        result["status"],
        result["calls"],
        snapshot["messages"][-1].text,
        flush=True,
    )

    return result


def verify_top_five(dataset):
    result = verify(4, dataset)
    meta = result["dataset"]
    with (Path(__file__).resolve().parents[1] / "data" / dataset).open(
        encoding="utf-8"
    ) as f:
        rows = list(csv.DictReader(f))

    def error(row):
        return Decimal(row[meta["predicted_col"]]) - Decimal(row[meta["actual_col"]])

    expected = sorted(rows, key=lambda row: abs(error(row)), reverse=True)[:5]
    receipts = result["tool_results"]
    ranking = next(
        r["data"]["ranking"] for r in receipts if r["tool_name"] == "rank_errors"
    )
    assert [(r["sample_id"], r["error"]) for r in ranking] == [
        (r[meta["id_col"]], float(error(r))) for r in expected
    ]
    inspected = {
        s["sample_id"]
        for r in receipts
        if r["tool_name"] == "inspect_samples"
        for s in r["data"]["samples"]
    }
    ids = {r[meta["id_col"]] for r in expected}
    assert ids <= inspected
    groups = [r["data"] for r in receipts if r["tool_name"] == "compare_groups"]
    group = next(g for g in groups if set(g["selected_ids"]) == ids)
    assert group["features"]
    for key, feature in group["features"].items():

        def numbers(selected, key=key):
            return [
                Decimal(row[key])
                for row in rows
                if row[key] and (row[meta["id_col"]] in ids) == selected
            ]

        a, b = numbers(True), numbers(False)
        left, right = sum(a) / len(a), sum(b) / len(b)
        assert (feature["selected_count"], feature["other_count"]) == (len(a), len(b))
        assert (
            feature["selected_mean"],
            feature["other_mean"],
            feature["difference"],
        ) == tuple(round(float(value), 3) for value in (left, right, left - right))
    assert all(r["sample_id"] in result["explanation"]["facts"] for r in ranking)


if __name__ == "__main__":
    for dataset in ("simulated_pv.csv", "simulated_gdp.csv"):
        verify_top_five(dataset)
