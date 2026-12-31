"""第二次暂停的用户说明、选择校验和恢复输入适配。"""

import json
import re
from typing import TypedDict


class Selection(TypedDict):
    sections: list[str]
    extra: str


HINT = (
    "回复“确认”即可采用推荐内容。也可以直接说要保留或删除的栏目，"
    "或补充具体分析要求。当前仅支持文字报告。"
)
RETRY = "请明确要保留或删除的栏目，或回复“确认”采用推荐内容。"

REASONS = {
    "误差排名": "定位偏差最大的样本",
    "原始样本": "核对原始值和样本特征",
    "原始行与误差核验": "按原始行复核预测偏差",
    "样本差值": "比较指定样本的数值特征",
    "特征对比": "查看两组特征均值的差异",
    "偏差原因假设": "结合证据讨论可能原因和局限",
    "进一步核查建议": "明确下一步需要核查的内容",
}


def report_notice(meta, receipts, recommended, warning=""):
    """只陈述实际成功的回执，推荐理由与已完成的工作分开。"""
    completed = []
    for receipt in receipts:
        name, data = receipt["tool_name"], receipt["data"]
        if name == "rank_errors":
            completed.append(f"按绝对误差排出了前 {len(data['ranking'])} 个样本")
        elif name == "inspect_samples":
            completed.append(f"回查了 {len(data['samples'])} 条原始记录")
        elif name == "compare_groups":
            if data["features"]:
                completed.append(f"比较了两组的 {len(data['features'])} 项数值特征")
            else:
                completed.append("两组没有共同的有效数值特征，暂时无法比较均值")
    target = meta["target"]
    detail = "，".join(completed) or "已收到工具回执"
    reasons = [REASONS[label] for label in recommended if label in REASONS]
    reason = "、".join(reasons) or "整理已获得的证据"
    text = f"本次{target}预测误差分析中，我{detail}。建议在报告中保留{'、'.join(recommended)}，方便你{reason}。"
    return f"{warning}\n{text}" if warning else text


def studio_prompt(prompt):
    """Studio 直接渲染中断值，使用自然语言而非键值表。"""
    lines = [
        prompt["notice"],
        "可选栏目：" + "、".join(prompt["options"]),
        "推荐栏目：" + "、".join(prompt["recommended"]),
        prompt["hint"],
        '在下方的双引号内输入中文，然后点击 Resume。例如 "确认。"',
    ]
    if prompt.get("error"):
        lines.append(prompt["error"])
    return "\n\n".join(lines)


def validate_selection(raw, options):
    if not isinstance(raw, dict):
        raise ValueError(RETRY)
    sections = raw.get("sections")
    if (
        not isinstance(sections, list)
        or not sections
        or not all(isinstance(s, str) and s.strip() for s in sections)
    ):
        raise ValueError("请至少保留一个可选栏目。")
    sections = list(dict.fromkeys(s.strip() for s in sections))
    if not set(sections) <= set(options):
        raise ValueError("有栏目不在本次可选范围内，请从上面的栏目中选择。")
    extra = raw.get("extra", "")
    if not isinstance(extra, str):
        raise ValueError("请用文字说明追加要求。")
    return {"sections": sections, "extra": extra.strip()}


def checked_intent(text, intent, options, recommended):
    """模型给出编辑意图，程序从本次候选名单计算最终栏目。"""
    if not isinstance(intent, dict) or intent.get("mode") not in (
        "recommended",
        "only",
    ):
        raise ValueError(RETRY)
    keep = intent.get("keep")
    remove = intent.get("remove")
    extra = intent.get("extra")
    if not all(
        isinstance(items, list) and all(isinstance(s, str) for s in items)
        for items in (keep, remove)
    ) or not isinstance(extra, str):
        raise ValueError(RETRY)
    if set(keep) & set(remove) or not set(keep + remove) <= set(options):
        raise ValueError("栏目选择有冲突或超出可选范围。请重新说明。")
    extra = extra.strip()
    if extra and extra not in text:
        raise ValueError("无法确认追加要求的原文，请重新说明。")
    if extra and extra in options:
        raise ValueError("请将可选栏目和额外要求分开说明。")
    if re.search(
        r"不确认|不能确认|不确定|暂不|先别|不知道|随便|看着办|没想好|[?？]", text
    ):
        raise ValueError(RETRY)
    if intent["mode"] == "only" and not keep:
        raise ValueError(RETRY)
    if not (keep or remove or extra) and not re.fullmatch(
        r"(?:确认|同意|可以|好[的]?|照办|就这样|生成报告|继续|没问题|行|(?:请|就)?按(?:照)?(?:默认|推荐)(?:的)?(?:栏目|内容|方案)?(?:生成(?:报告)?|执行|继续|来)?)[。！!\s]*",
        text,
    ):
        raise ValueError(RETRY)
    # 只校验明确的否定和冲突，复杂表达仍由模型理解。
    for name in options:
        if name not in text:
            continue
        label = re.escape(name)
        protected = re.search(
            r"(?:不要|别|请勿|不用|不必|不想)\s*(?:删除|移除|去掉|删掉|删)\s*" + label,
            text,
        )
        if protected and (
            name in remove
            or (
                name not in keep
                and (intent["mode"] == "only" or name not in recommended)
            )
        ):
            raise ValueError("无法确认是否删除该栏目，请重新说明。")
        if (
            not protected
            and re.search(
                r"(?:不要|删除|去掉|移除|删掉|不需要|取消)\s*"
                + label
                + "|"
                + label
                + r"\s*(?:不要|不需要|删除|去掉|取消)",
                text,
            )
            and name not in remove
        ):
            raise ValueError("请确认你希望删除的栏目。")
        if (
            re.search(
                r"(?:保留|留下|保有|加入|增加)\s*"
                + label
                + "|"
                + label
                + r"\s*(?:保留|留下)",
                text,
            )
            and name not in keep
        ):
            raise ValueError("请确认你希望保留的栏目。")
    if not extra and re.search(
        r"图表|图形|对比图|分布图|散点图|折线图|柱状图|直方图|可视化", text
    ):
        raise ValueError("请明确要增加的图表内容。")
    if (
        re.search(r"(?:另外|额外|再|还要|增加|添加|补充|追加|加上)", text)
        and not extra
        and not keep
    ):
        raise ValueError("请明确要增加的内容。")
    base = recommended if intent["mode"] == "recommended" else []
    sections = [name for name in [*base, *keep] if name not in remove]
    return validate_selection({"sections": sections, "extra": extra}, options)


def parse_report_selection(raw, options, recommended, model):
    """接收 Studio 字符串标量、旧 JSON 字符串或直接传入的对象。"""
    if isinstance(raw, str):
        raw = raw.strip()
        if raw.startswith(("{", "[", '"')):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError(RETRY) from None
    if not isinstance(raw, str):
        return validate_selection(raw, options)
    if not raw.strip():
        raise ValueError(RETRY)
    try:
        intent = model.parse_report_intent(raw, options, recommended)
    except Exception as exc:
        raise ValueError(
            "暂时无法理解这次回复。请重试，或直接选择本次可用的栏目。"
        ) from exc
    return checked_intent(raw, intent, options, recommended)


def visible_facts(facts, sections, options):
    """仅调整报告展示。原始事实、编号和工具回执仍可在状态中核查。"""
    omitted = set(options) - set(sections)
    if "原始行与误差核验" in sections or "样本差值" in sections:
        omitted.discard("原始样本")
    parts = []
    for block in facts.split("\n\n"):
        heading = re.match(r"\*\*E\d+ · (.+?)\*\*", block)
        if heading and heading[1] in omitted:
            continue
        if "样本差值" in omitted and re.match(r"\*\*E\d+ / E\d+ · 样本差值", block):
            continue
        parts.append(block)
    return "\n\n".join(parts)
