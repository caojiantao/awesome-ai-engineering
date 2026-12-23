"""任务 07：基于 golden dataset 的原生 LLM Evaluation。"""

import json
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from ai_engineering_phase_02.task_06_prompt_metrics import MeasuredTextResponse


class DatasetError(ValueError):
    """Golden dataset 的文件内容不满足评估契约。"""


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """一个可重复执行的输入及期望答案。"""

    case_id: str
    input: str
    expected: str


@dataclass(frozen=True, slots=True)
class GoldenDataset:
    """带版本的数据集；版本变化时评估结果不能直接横向比较。"""

    name: str
    version: str
    cases: tuple[EvaluationCase, ...]


@dataclass(frozen=True, slots=True)
class FailedCase:
    """保留错误类型和消息，便于定位回归而不只观察聚合分数。"""

    case_id: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """一次完整评估的结果和运行上下文。"""

    dataset_name: str
    dataset_version: str
    prompt_name: str
    prompt_version: str
    model: str
    total_cases: int
    successful_cases: int
    exact_matches: int
    exact_match_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_estimated_cost: Decimal
    failed_cases: tuple[FailedCase, ...]


CaseExecutor = Callable[[EvaluationCase], Awaitable[MeasuredTextResponse]]


def load_golden_dataset(path: Path) -> GoldenDataset:
    """从 JSON 加载数据集，并在发起任何模型请求前完成结构校验。"""

    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("dataset root must be an object")
        name = _required_string(payload, "name")
        version = _required_string(payload, "version")
        raw_cases = payload["cases"]
        if not isinstance(raw_cases, list) or not raw_cases:
            raise TypeError("cases must be a non-empty list")
        cases = tuple(_parse_case(item) for item in raw_cases)
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise DatasetError(f"invalid golden dataset: {exc}") from exc

    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise DatasetError("evaluation case ids must be unique")
    return GoldenDataset(name, version, cases)


async def evaluate(dataset: GoldenDataset, executor: CaseExecutor) -> EvaluationReport:
    """顺序执行数据集，统计质量、延迟、token、成本并保留失败样例。"""

    if not dataset.cases:
        raise ValueError("dataset must contain at least one case")

    responses: list[MeasuredTextResponse] = []
    failures: list[FailedCase] = []
    exact_matches = 0

    # 先顺序执行以避免评估器自身制造限流；并发评估应在后续加入显式并发上限。
    for case in dataset.cases:
        try:
            result = await executor(case)
        except Exception as exc:
            failures.append(FailedCase(case.case_id, type(exc).__name__, str(exc)))
            continue
        responses.append(result)
        if _normalize(result.response.text) == _normalize(case.expected):
            exact_matches += 1

    if not responses:
        raise RuntimeError("all evaluation cases failed; no metrics can be produced")

    # 同一份报告必须属于同一 Prompt 和模型，否则聚合指标失去可解释性。
    prompt_names = {item.metrics.prompt_name for item in responses}
    prompt_versions = {item.metrics.prompt_version for item in responses}
    models = {item.metrics.model for item in responses}
    if len(prompt_names) != 1 or len(prompt_versions) != 1 or len(models) != 1:
        raise ValueError("evaluation responses must use one prompt version and one model")

    latencies = [item.metrics.latency_ms for item in responses]
    return EvaluationReport(
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        prompt_name=next(iter(prompt_names)),
        prompt_version=next(iter(prompt_versions)),
        model=next(iter(models)),
        total_cases=len(dataset.cases),
        successful_cases=len(responses),
        exact_matches=exact_matches,
        # 调用失败同样是用户拿不到正确答案，因此准确率分母使用全部 case。
        exact_match_rate=exact_matches / len(dataset.cases),
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        total_input_tokens=sum(item.metrics.usage.input_tokens for item in responses),
        total_output_tokens=sum(item.metrics.usage.output_tokens for item in responses),
        total_estimated_cost=sum(
            (item.metrics.estimated_cost for item in responses), start=Decimal(0)
        ),
        failed_cases=tuple(failures),
    )


def write_report(report: EvaluationReport, path: Path) -> None:
    """将报告持久化为适合版本对比的 UTF-8 JSON。"""

    payload = asdict(report)
    # JSON 没有 Decimal 类型，使用字符串可避免转成 float 后丢失金额精度。
    payload["total_estimated_cost"] = str(report.total_estimated_cost)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _parse_case(payload: Any) -> EvaluationCase:
    if not isinstance(payload, dict):
        raise TypeError("each case must be an object")
    return EvaluationCase(
        case_id=_required_string(payload, "id"),
        input=_required_string(payload, "input"),
        expected=_required_string(payload, "expected"),
    )


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{key} must be a non-empty string")
    return value


def _normalize(text: str) -> str:
    """Exact Match 仅做首尾空白和大小写归一化，不暗中放宽语义标准。"""

    return text.strip().casefold()


def _percentile(values: Sequence[float], quantile: float) -> float:
    """使用 nearest-rank 计算百分位，适合小型学习数据集且规则容易复现。"""

    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]
