"""Map confirmed V8 outputs to report views without running analysis."""

import re

from report import error_direction, numbered_evidence


def report_data(state):
    result = state["result"]
    sections = result["report"]["sections"]
    meta = result["dataset"]
    summary = result.get("explanation") or {}
    evidence = numbered_evidence(result["tool_results"])
    data = {
        "filename": meta["filename"],
        "total": meta["rows"],
        "headers": meta["fields"],
        "actualCol": meta["actual_col"],
        "predictedCol": meta["predicted_col"],
        "core": (summary.get("finding") or findings(result))
        if "误差排名" in sections
        else "",
        "target": meta["target"],
        "unit": meta["value_unit"],
        "errorUnit": meta["error_unit"],
        "featureUnits": meta["feature_units"],
        "sections": sections,
        "extra": result["report"]["extra"],
        "status": result["status"],
        "notice": result.get("notice", "").replace(
            "当前版本仅支持文字报告，无法绘制图表。", "HTML 使用已确认栏目的固定模板。"
        ),
        "rankings": [],
        "samples": [],
        "groups": [],
        "summary": {},
        "references": {},
        "source": [],
        "peers": {},
    }
    rows = {row["sample_id"]: row for row in state["data"]}
    for eid, receipt in evidence.items():
        payload = receipt["data"]
        if "误差排名" in sections and receipt["tool_name"] == "rank_errors":
            data["rankings"].append({"eid": eid, **payload})
        if {"原始样本", "原始行与误差核验"}.intersection(sections) and receipt[
            "tool_name"
        ] == "inspect_samples":
            data["samples"].extend(
                {**row, "eid": eid, "error": payload["error"][row["sample_id"]]}
                for row in payload["samples"]
            )
        if "特征对比" in sections and receipt["tool_name"] == "compare_groups":
            data["groups"].append({"eid": eid, **payload})
        if "特征对比" in sections and "原始样本" in sections:
            for item in payload.get("sample_comparisons", []):
                sid = item["sample_id"]
                if sid in rows:
                    data["peers"][sid] = {
                        "eid": eid,
                        **{
                            key: item.get(key)
                            for key in ("support_id", "counter_id")
                            if item.get(key) in rows and item[key] != sid
                        },
                    }
    data["source"] = [
        {"sample_id": r["sample_id"], "line": r["csv_line"], "raw": r["raw"]}
        for r in state["data"]
    ]
    for label, key in (("偏差原因假设", "hypotheses"), ("进一步核查建议", "checks")):
        if label in sections:
            data["summary"][label] = summary.get(key) or "本次未获得该项结论。"
    if "样本差值" in sections:
        data["summary"]["样本差值"] = next(
            (b for b in summary.get("facts", "").split("\n\n") if " · 样本差值（" in b),
            "本次没有可展示的差值。",
        )
    if any(name in data["summary"] for name in ("偏差原因假设", "进一步核查建议")):
        for eid in summary.get("evidence_ids", []):
            if eid in evidence:
                data["references"][eid] = evidence[eid]["evidence"]
    for body in [data["core"], *data["summary"].values()]:
        for eid in re.findall(r"\bE\d+\b", body, flags=re.ASCII):
            if eid in evidence:
                data["references"][eid] = evidence[eid]["evidence"]
    return data


def findings(result):
    """Use the first ranked receipt and its matching inspection, never infer a rank."""
    evidence = numbered_evidence(result["tool_results"])
    ranked = next(
        (
            (eid, r["data"]["ranking"][0])
            for eid, r in evidence.items()
            if r["tool_name"] == "rank_errors" and r["data"]["ranking"]
        ),
        None,
    )
    if not ranked:
        for eid, receipt in evidence.items():
            if receipt["tool_name"] == "inspect_samples":
                ids = [r["sample_id"] for r in receipt["data"]["samples"]]
                return f"已回查 {len(ids)} 个样本，包括{'、'.join(ids[:3])}（{eid}）。"
        return "本次未取得误差排名。"

    eid, row = ranked
    sid = row["sample_id"]
    unit = result["dataset"]["error_unit"]
    direction = error_direction(row["error"]) if row["error"] else "与实际值一致"
    text = f"{sid} 的绝对误差最大，预测值{direction}，误差为 {row['error']}{unit}（{eid}）。"
    for ref, receipt in evidence.items():
        if receipt["tool_name"] != "inspect_samples":
            continue
        sample = next(
            (s for s in receipt["data"]["samples"] if s["sample_id"] == sid), None
        )
        if sample:
            fields = [
                f"{k} {v}{result['dataset']['feature_units'].get(k, '')}"
                for k, v in sample["features"].items()
                if v is not None
            ]
            if fields:
                text += "该样本的原始特征包括 " + "、".join(fields[:3]) + f"（{ref}）。"
            break
    return text


def conclusion(result):
    summary = result.get("explanation") or {}
    parts = [result.get("notice"), "**主要发现**\n\n" + findings(result)]
    if summary.get("finding"):
        parts.append(summary["finding"])
    if summary.get("hypotheses"):
        parts.append("**可能原因**\n\n" + summary["hypotheses"])
    parts.append("**证据局限**\n\n现有记录只能说明样本差异，无法确定因果关系。")
    if summary.get("checks"):
        parts.append("**进一步核查**\n\n" + summary["checks"])
    return "\n\n".join(filter(None, parts))
