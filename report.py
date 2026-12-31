"""由成功工具回执生成可复核的事实，解释模型只引用证据编号。"""


def error_direction(error):
    if error > 0:
        return "高估"
    if error < 0:
        return "低估"
    return "一致"


def numbered_evidence(results):
    successful = (r for r in results if r["status"] == "success")
    return {f"E{i}": r for i, r in enumerate(successful, 1)}


def build_facts(results, selection, dataset_meta):
    meta = dataset_meta
    value_unit = meta.get("value_unit", "")
    error_unit = meta.get("error_unit", "")
    units = meta.get("feature_units", {})
    sections = (selection or {}).get("sections", [])
    evidence = numbered_evidence(results)
    if not evidence:
        return ""
    labels = {
        "rank_errors": "误差排名",
        "inspect_samples": "原始样本",
        "compare_groups": "特征对比",
    }
    blocks = []
    inspected = {}
    for eid, receipt in evidence.items():
        name, data = receipt["tool_name"], receipt["data"]
        if name not in labels:
            continue
        title = labels[name]
        if (
            name == "inspect_samples"
            and title not in sections
            and "原始行与误差核验" in sections
        ):
            title = "原始行与误差核验"
        lines = [f"**{eid} · {title}**"]
        if name == "compare_groups":
            lines.append(
                f"入选组（{data['selected_count']} 条）与其余组（{data['other_count']} 条），差值为入选组减其余组。"
            )
            if not data["features"]:
                lines.append(data["notice"])
            for key, feature in data["features"].items():
                unit = units.get(key, "")
                delta_unit = "个百分点" if unit == "%" else unit
                lines.append(
                    f"- {key}：{feature['selected_mean']}{unit}（有效 {feature['selected_count']} 条）"
                    f"对 {feature['other_mean']}{unit}（有效 {feature['other_count']} 条），"
                    f"差 {feature['difference']}{delta_unit}。"
                )
        else:
            ranking = name == "rank_errors"
            rows = data["ranking"] if ranking else data["samples"]
            for index, row in enumerate(rows, 1):
                sid = row["sample_id"]
                error = row["error"] if ranking else data["error"][sid]
                prefix = f"第 {index} 名 · " if ranking else ""
                text = (
                    f"- {prefix}{sid}（CSV 第 {row['csv_line']} 行）：实际 {row['actual']}{value_unit}，"
                    f"预测 {row['predicted']}{value_unit}，误差 {error}{error_unit}（{error_direction(error)}）"
                )
                if not ranking:
                    inspected[sid] = (eid, row)
                    for key, value in row["features"].items():
                        display = (
                            "缺失" if value is None else f"{value}{units.get(key, '')}"
                        )
                        text += f"，{key} {display}"
                lines.append(text + "。")
        # 栏目决定展示顺序，追加回查及其他已取得的证据仍可追溯。
        order = sections.index(title) if title in sections else len(sections)
        blocks.append((order, "\n".join(lines)))
    if not blocks:
        return ""
    header = f"{meta.get('target', '预测目标')} · {meta.get('filename', '')}（误差为预测减实际）"
    if meta.get("simulated"):
        header += " · 模拟数据"
    parts = [header, *(body for _, body in sorted(blocks, key=lambda item: item[0]))]
    if len(inspected) == 2 and any(
        "对比" in s or "比较" in s or "差值" in s for s in sections
    ):
        (left, (a, first)), (right, (b, second)) = inspected.items()
        changes = []
        for key, value in first["features"].items():
            other = second["features"].get(key)
            if isinstance(value, (float, int)) and isinstance(other, (float, int)):
                unit = units.get(key, "")
                changes.append(
                    f"{key} {round(value - other, 3)}{'个百分点' if unit == '%' else unit}"
                )
        if changes:
            parts.append(
                f"**{a} / {b} · 样本差值（{left} 减 {right}）**\n" + "，".join(changes)
            )
    return "\n\n".join(parts)
