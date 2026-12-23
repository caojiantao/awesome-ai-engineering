import json
from decimal import Decimal
from pathlib import Path

import pytest

from ai_engineering_phase_02.models import TextResponse, TokenUsage
from ai_engineering_phase_02.task_06_prompt_metrics import (
    InvocationMetrics,
    MeasuredTextResponse,
)
from ai_engineering_phase_02.task_07_evaluation import (
    DatasetError,
    EvaluationCase,
    GoldenDataset,
    evaluate,
    load_golden_dataset,
    write_report,
)


def _measured_response(text: str, latency_ms: float, tokens: int = 3) -> MeasuredTextResponse:
    usage = TokenUsage(tokens - 1, 1, tokens)
    response = TextResponse("response-id", "test-model", text, usage)
    metrics = InvocationMetrics(
        prompt_name="sentiment",
        prompt_version="v1",
        model="test-model",
        latency_ms=latency_ms,
        usage=usage,
        estimated_cost=Decimal("0.001"),
    )
    return MeasuredTextResponse(response, metrics)


def test_load_golden_dataset() -> None:
    path = Path(__file__).parent.parent / "datasets" / "task_07_sentiment_golden.json"

    dataset = load_golden_dataset(path)

    assert dataset.name == "sentiment-baseline"
    assert dataset.version == "1.0.0"
    assert len(dataset.cases) == 3


def test_load_golden_dataset_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text(
        json.dumps(
            {
                "name": "dataset",
                "version": "v1",
                "cases": [
                    {"id": "case-1", "input": "a", "expected": "x"},
                    {"id": "case-1", "input": "b", "expected": "y"},
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="unique"):
        load_golden_dataset(path)


@pytest.mark.asyncio
async def test_evaluate_aggregates_quality_latency_usage_and_cost() -> None:
    dataset = GoldenDataset(
        "sentiment-baseline",
        "1.0.0",
        (
            EvaluationCase("case-1", "很好", "positive"),
            EvaluationCase("case-2", "很差", "negative"),
            EvaluationCase("case-3", "一般", "neutral"),
        ),
    )
    results = {
        "case-1": _measured_response(" Positive ", 10),
        "case-2": _measured_response("positive", 30),
        "case-3": _measured_response("neutral", 20),
    }

    async def executor(case: EvaluationCase) -> MeasuredTextResponse:
        return results[case.case_id]

    report = await evaluate(dataset, executor)

    assert report.exact_matches == 2
    assert report.exact_match_rate == pytest.approx(2 / 3)
    assert report.p50_latency_ms == 20
    assert report.p95_latency_ms == 30
    assert report.total_input_tokens == 6
    assert report.total_output_tokens == 3
    assert report.total_estimated_cost == Decimal("0.003")


@pytest.mark.asyncio
async def test_evaluate_records_failure_and_counts_it_as_incorrect() -> None:
    dataset = GoldenDataset(
        "dataset",
        "v1",
        (
            EvaluationCase("ok", "a", "yes"),
            EvaluationCase("failed", "b", "yes"),
        ),
    )

    async def executor(case: EvaluationCase) -> MeasuredTextResponse:
        if case.case_id == "failed":
            raise TimeoutError("model timeout")
        return _measured_response("yes", 10)

    report = await evaluate(dataset, executor)

    assert report.successful_cases == 1
    assert report.exact_match_rate == 0.5
    assert report.failed_cases[0].error_type == "TimeoutError"
    assert report.failed_cases[0].message == "model timeout"


@pytest.mark.asyncio
async def test_evaluate_rejects_mixed_model_context() -> None:
    dataset = GoldenDataset(
        "dataset",
        "v1",
        (EvaluationCase("one", "a", "yes"), EvaluationCase("two", "b", "yes")),
    )

    async def executor(case: EvaluationCase) -> MeasuredTextResponse:
        result = _measured_response("yes", 10)
        if case.case_id == "two":
            metrics = result.metrics
            return MeasuredTextResponse(
                TextResponse("id", "other-model", "yes", result.response.usage),
                InvocationMetrics(
                    metrics.prompt_name,
                    metrics.prompt_version,
                    "other-model",
                    metrics.latency_ms,
                    metrics.usage,
                    metrics.estimated_cost,
                ),
            )
        return result

    with pytest.raises(ValueError, match="one prompt version and one model"):
        await evaluate(dataset, executor)


@pytest.mark.asyncio
async def test_write_report_preserves_decimal_as_string(tmp_path: Path) -> None:
    dataset = GoldenDataset("dataset", "v1", (EvaluationCase("one", "a", "yes"),))

    async def executor(case: EvaluationCase) -> MeasuredTextResponse:
        return _measured_response("yes", 12.5)

    report = await evaluate(dataset, executor)
    report_path = tmp_path / "report.json"
    write_report(report, report_path)

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["dataset_version"] == "v1"
    assert payload["total_estimated_cost"] == "0.001"
    assert payload["failed_cases"] == []
