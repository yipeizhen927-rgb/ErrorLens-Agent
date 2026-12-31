"""预测误差工具共用当前任务的 CSV 快照。"""

import csv
import io
import json
import math
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from statistics import mean

from langchain.tools import ToolRuntime, tool

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_DATASET = "simulated_pv.csv"
SOURCE = f"data/{DEFAULT_DATASET}"


@dataclass
class DatasetSpec:
    filename: str
    id_col: str = "sample_id"
    actual_col: str = "actual"
    predicted_col: str = "predicted"
    target: str = "预测目标"
    value_unit: str = ""
    error_unit: str = ""
    feature_units: dict[str, str] = field(default_factory=dict)


def dataset_spec(filename: str) -> DatasetSpec:
    # 兼容旧的 build_graph(source="data/xxx.csv") 调用。
    filename = filename.removeprefix("data/")
    config = DATA_DIR / "datasets.json"
    if DATA_DIR.is_symlink() or config.is_symlink():
        raise ValueError("数据目录和字段配置须为项目内的普通目录与文件。")
    mappings = json.loads(config.read_text(encoding="utf-8"))
    return DatasetSpec(filename=filename, **mappings.get(filename, {}))


class DatasetUnavailable(ValueError):
    """文件名合法，但文件不存在或不可读。"""


def csv_path(filename: str) -> Path:
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or "\0" in filename
    ):
        raise ValueError("数据集须为 data 目录内的 CSV 文件名。")
    path = DATA_DIR / filename
    if path.suffix.lower() != ".csv" or DATA_DIR.is_symlink() or path.is_symlink():
        raise ValueError("请指定 data 目录内存在的普通 CSV 文件。")
    if not path.is_file():
        raise DatasetUnavailable("找不到 data 目录中的 CSV 文件。")
    return path


def feature_value(value):
    if value is None or not value.strip():
        return None
    try:
        number = float(value)
    except ValueError:
        return value
    return number if math.isfinite(number) else None


def read_snapshot(spec: DatasetSpec) -> bytes | None:
    """预检查和严格加载使用同一份文件内容，避免两次读取之间文件发生变化。"""
    try:
        return csv_path(spec.filename).read_bytes()
    except (DatasetUnavailable, OSError):
        return None


def csv_reader(snapshot: bytes):
    return csv.DictReader(
        io.StringIO(snapshot.decode("utf-8-sig"), newline=""), strict=True
    )


def inspect_dataset(filename: DatasetSpec | str) -> dict:
    """仅检查数据条件，返回可存入线程的元信息，不生成预测样本。"""
    spec = dataset_spec(filename) if isinstance(filename, str) else filename
    return inspect_snapshot(spec, read_snapshot(spec))


def empty_check(spec: DatasetSpec) -> dict:
    return {
        "dataset_status": "incomplete",
        "fields": [],
        "missing_required_columns": [],
        "missing_values": {},
        "invalid_values": {},
        "row_count": 0,
        "available_features": [],
        "comparable_features": [],
        "id_col": spec.id_col,
        "actual_col": spec.actual_col,
        "predicted_col": spec.predicted_col,
        "issues": [],
    }


def inspect_injected(spec: DatasetSpec, rows: list[dict]) -> dict:
    """注入样本使用标准化列名，按实际值检查，不能仅凭来源认定完整。"""
    result = empty_check(spec)
    result["row_count"] = len(rows)
    if not rows:
        result["issues"].append("数据集没有样本")
        return result
    result["fields"] = list(rows[0].get("raw") or rows[0])
    features = sorted({name for row in rows for name in row.get("features", {})})
    result["available_features"] = features
    counts = dict.fromkeys(features, 0)
    seen = set()
    for line, row in enumerate(rows, 2):
        line = row.get("csv_line", line)
        for key, name in (
            ("sample_id", spec.id_col),
            ("actual", spec.actual_col),
            ("predicted", spec.predicted_col),
        ):
            value = row.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                result["missing_values"].setdefault(name, []).append(line)
            elif key == "sample_id":
                if not isinstance(value, str) or value in seen:
                    result["invalid_values"].setdefault(name, []).append(line)
                else:
                    seen.add(value)
            elif (
                not isinstance(value, (float, int))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                result["invalid_values"].setdefault(name, []).append(line)
        if "features" not in row or "csv_line" not in row:
            result["issues"].append(f"第 {line} 行缺少标准化样本字段")
        for name, value in row.get("features", {}).items():
            if value is None:
                result["missing_values"].setdefault(name, []).append(line)
            elif isinstance(value, (float, int)) and math.isfinite(value):
                counts[name] += 1
    result["comparable_features"] = [
        name for name, count in counts.items() if count >= 2
    ]
    return finish_check(result, (spec.id_col, spec.actual_col, spec.predicted_col))


def inspect_snapshot(spec: DatasetSpec, snapshot: bytes | None) -> dict:
    required = (spec.id_col, spec.actual_col, spec.predicted_col)
    result = empty_check(spec)
    issues = result["issues"]
    if snapshot is None:
        issues.append("找不到或无法读取 CSV 文件")
        return result

    try:
        reader = csv_reader(snapshot)
        header = reader.fieldnames or []
        result["fields"] = header
        result["missing_required_columns"] = [
            key for key in required if key not in header
        ]
        if len(set(required)) != 3:
            issues.append("ID、实际值和预测值必须映射到不同列")
        if len(header) != len(set(header)):
            issues.append("表头重复")
            return result
        if not header or any(not key.strip() for key in header):
            issues.append("表头为空或包含空列名")
        features = [key for key in header if key not in required]
        result["available_features"] = features
        counts = dict.fromkeys(features, 0)
        seen = set()
        for row in reader:
            line = reader.line_num
            result["row_count"] += 1
            if None in row:
                issues.append(f"第 {line} 行字段数量超过表头")
            for key in header:
                raw = row[key]
                if raw is None or not raw.strip():
                    result["missing_values"].setdefault(key, []).append(line)
                elif key == spec.id_col:
                    sid = raw.strip()
                    if sid in seen:
                        result["invalid_values"].setdefault(key, []).append(line)
                    seen.add(sid)
                elif key in required:
                    if not isinstance(feature_value(raw), float):
                        result["invalid_values"].setdefault(key, []).append(line)
                elif isinstance(feature_value(raw), float):
                    counts[key] += 1
        result["comparable_features"] = [
            key for key, count in counts.items() if count >= 2
        ]
        if not result["row_count"]:
            issues.append("CSV 没有数据行")
    except (UnicodeDecodeError, csv.Error):
        issues.append("CSV 格式或 UTF-8 编码错误")
    return finish_check(result, required)


def finish_check(result, required):
    if not (
        result["issues"]
        or result["missing_required_columns"]
        or result["invalid_values"]
        or any(key in result["missing_values"] for key in required)
    ):
        result["dataset_status"] = "ready"
    return result


def load_samples(
    spec: DatasetSpec | str = DEFAULT_DATASET, *, snapshot: bytes | None = None
):
    if isinstance(spec, str):
        spec = dataset_spec(spec)
    if snapshot is None:
        snapshot = csv_path(spec.filename).read_bytes()
    required = (spec.id_col, spec.actual_col, spec.predicted_col)
    rows, ids = [], set()
    try:
        reader = csv_reader(snapshot)
        header = reader.fieldnames or []
        if (
            len(set(required)) != 3
            or not set(required) <= set(header)
            or len(header) != len(set(header))
            or any(not name.strip() for name in header)
        ):
            raise ValueError(
                "CSV 需要唯一表头及三个不同的必需列：" + "、".join(required)
            )
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"第 {line} 行字段数量超过表头。")
            sid = (row[spec.id_col] or "").strip()
            if not sid or sid in ids:
                raise ValueError(f"第 {line} 行样本 ID 须非空且唯一。")
            actual, predicted = (feature_value(row[col]) for col in required[1:])
            if not isinstance(actual, float) or not isinstance(predicted, float):
                raise ValueError(f"第 {line} 行实际值和预测值须为有限数值。")
            features = {
                key: feature_value(value)
                for key, value in row.items()
                if key not in required
            }
            rows.append(
                {
                    "sample_id": sid,
                    "csv_line": line,
                    "actual": actual,
                    "predicted": predicted,
                    "features": features,
                    "raw": dict(row),
                }
            )
            ids.add(sid)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("请使用格式正确的 UTF-8 CSV 文件。") from exc
    if not rows:
        raise ValueError("CSV 至少需要一条记录。")
    return rows


def references(rows, source):
    return [f"{source}:{r['csv_line']} {r['sample_id']}" for r in rows]


def select(rows, ids):
    index = {r["sample_id"]: r for r in rows}
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= index.keys():
        raise ValueError("请提供存在且不重复的样本 ID。")
    return [index[key] for key in ids]


def signed_error(row):
    # 使用十进制相减，避免相同误差因浮点尾差改变顺序。
    return Decimal(str(row["predicted"])) - Decimal(str(row["actual"]))


@tool
def rank_errors(task: str, runtime: ToolRuntime, top_k: int = 3) -> dict:
    """按预测减实际的绝对值降序，返回前 K 条，同误差按文件顺序。"""
    rows = runtime.state["data"]
    if not 1 <= top_k <= len(rows):
        raise ValueError(f"筛选数量须在 1 至 {len(rows)} 之间。")
    ranked = []
    for row in rows:
        error = signed_error(row)
        ranked.append(
            {key: row[key] for key in ("sample_id", "csv_line", "actual", "predicted")}
            | {"error": float(error), "abs_error": float(abs(error))}
        )
    ranked.sort(key=lambda r: r["abs_error"], reverse=True)
    return {
        "data": {"total": len(rows), "top_k": top_k, "ranking": ranked[:top_k]},
        "evidence": references(ranked[:top_k], runtime.state.get("source", SOURCE)),
    }


@tool
def inspect_samples(task: str, sample_ids: list[str], runtime: ToolRuntime) -> dict:
    """按指定 ID 和顺序取回原始样本、特征与文件行号。"""
    rows = select(runtime.state["data"], sample_ids)
    return {
        "data": {
            "samples": rows,
            "sample_count": len(rows),
            "total": len(runtime.state["data"]),
            "error": {r["sample_id"]: float(signed_error(r)) for r in rows},
        },
        "evidence": references(rows, runtime.state.get("source", SOURCE)),
    }


@tool
def compare_groups(task: str, sample_ids: list[str], runtime: ToolRuntime) -> dict:
    """计算所选组和其余样本各原始特征的均值及均值差。"""
    rows = runtime.state["data"]
    selected = select(rows, sample_ids)
    rest = [r for r in rows if r["sample_id"] not in sample_ids]
    if not rest:
        raise ValueError("对照组为空，请减少筛选数量。")
    feature_names = sorted({name for row in rows for name in row["features"]})
    features = {}
    for key in feature_names:
        values = [
            [
                value
                for row in group
                if isinstance(value := row["features"].get(key), (float, int))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ]
            for group in (selected, rest)
        ]
        if not all(values):
            continue
        a, b = map(mean, values)
        features[key] = {
            "selected_mean": round(a, 3),
            "other_mean": round(b, 3),
            "difference": round(a - b, 3),
            "selected_count": len(values[0]),
            "other_count": len(values[1]),
        }
    return {
        "data": {
            "selected_count": len(selected),
            "other_count": len(rest),
            "selected_ids": sample_ids,
            "other_ids": [r["sample_id"] for r in rest],
            "features": features,
            "notice": "" if features else "证据不足：两组没有共同的有效数值特征。",
        },
        "evidence": references(selected + rest, runtime.state.get("source", SOURCE)),
    }
