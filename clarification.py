"""依据当前快照限定第一轮澄清的可执行范围。"""

RESTART = "请将修正后的 CSV 放入 data 目录，检查字段映射后新建分析 Thread。当前 Thread 的恢复输入只能提交文字。"


def describe_gaps(check):
    problems = list(check["issues"])
    missing = check["missing_required_columns"]
    if missing:
        problems.append("缺少必需列 " + "、".join(missing))
    for key in ("id_col", "actual_col", "predicted_col"):
        name = check[key]
        for field, reason in (
            ("missing_values", "缺失"),
            ("invalid_values", "无效或重复"),
        ):
            lines = check[field].get(name, [])
            if lines:
                sample = "、".join(map(str, lines[:5]))
                problems.append(
                    f"{name} {reason}（第 {sample} 行，共 {len(lines)} 行）"
                )
    return "；".join(problems)


def available_options(check, meta, rows, *, limit=5):
    """模型挑选和排序，显示文案只使用已核实的列、目标和数量。"""
    if check["dataset_status"] != "ready":
        options = {"replace": "修正 CSV 后放入 data 目录并新建分析 Thread"}
        if check["fields"]:
            options["mapping"] = "检查 data/datasets.json 中的必需列映射"
            options["structure"] = "查看当前表头和缺失位置，确认需要补充的内容"
        else:
            options["filename"] = "核对文件名、CSV 格式和 UTF-8 编码"
        return options

    count = check["row_count"]
    target = meta["target"]
    k = min(limit, count)
    options = {
        "rank": f"找出{target}绝对预测误差最大的 {k} 个样本",
        "inspect": f"按 {check['id_col']} 回查指定样本的实际值、预测值和原始记录",
    }
    if count > 1:
        options["review"] = f"回查{target}误差最大的 {k} 个样本，核对偏差方向和原始记录"
    size = min(limit, count - 1)
    for index, key in enumerate(check["comparable_features"]):
        # 两组均须有有效值。若特征有缺口，锚定真实样本而非假设排名组都有数据。
        valid = [
            row["sample_id"]
            for row in rows
            if isinstance(row["features"].get(key), (int, float))
        ]
        if len(valid) < 2:
            continue
        if len(valid) == count:
            scope = f"误差最大的 {size} 个样本"
        else:
            scope = f"样本 {valid[0]} "
        option_id = "compare" if index == 0 else f"compare_{index + 1}"
        options[option_id] = f"比较{scope}与其余样本的 {key} 均值差异"
    return options


def clarification_text(check, meta, question):
    if check["dataset_status"] != "ready":
        context = f"当前数据无法计算预测误差。{describe_gaps(check)}。"
        return f"{context}\n{RESTART}\n{question}"
    context = f"当前数据有 {check['row_count']} 条记录，预测目标为{meta['target']}。"
    if check["comparable_features"]:
        context += (
            "可比较的数值特征包括 " + "、".join(check["comparable_features"][:3]) + "。"
        )
    return f"{context}\n{question}"
