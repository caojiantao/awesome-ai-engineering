import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from ai_engineering_phase_02.task_09_live_evaluation import (
    LiveEvaluationConfig,
    run_live_evaluation,
)


def test_live_config_requires_provider_neutral_environment() -> None:
    with pytest.raises(ValueError, match="LLM_API_KEY, LLM_BASE_URL, LLM_MODEL"):
        LiveEvaluationConfig.from_environment({})


def test_live_config_parses_decimal_prices() -> None:
    config = LiveEvaluationConfig.from_environment(
        {
            "LLM_API_KEY": "secret",
            "LLM_BASE_URL": "https://compatible.example/v1",
            "LLM_MODEL": "test-model",
            "LLM_INPUT_PRICE_PER_MILLION": "2.50",
            "LLM_OUTPUT_PRICE_PER_MILLION": "10.00",
        }
    )

    assert config.input_price_per_million == Decimal("2.50")
    assert config.output_price_per_million == Decimal("10.00")


@pytest.mark.asyncio
async def test_run_live_evaluation_connects_dataset_client_and_report(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            {
                "name": "small-live-check",
                "version": "v1",
                "cases": [
                    {"id": "one", "input": "很好", "expected": "positive"},
                    {"id": "two", "input": "很差", "expected": "negative"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    answers = iter(["positive", "negative"])

    async def handler(request: httpx.Request) -> httpx.Response:
        answer = next(answers)
        return httpx.Response(
            200,
            json={
                "id": "response-id",
                "model": "test-model",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": answer}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
            },
        )

    report_path = tmp_path / "reports" / "result.json"
    report = await run_live_evaluation(
        LiveEvaluationConfig(
            "secret",
            "https://compatible.example/v1",
            "test-model",
            Decimal("1"),
            Decimal("2"),
        ),
        dataset_path,
        report_path,
        http_transport=httpx.MockTransport(handler),
    )

    assert report.exact_match_rate == 1
    assert report.total_input_tokens == 20
    assert report.total_output_tokens == 2
    assert report_path.exists()
    saved_report = report_path.read_text(encoding="utf-8")
    assert "secret" not in saved_report
    assert '"dataset_name": "small-live-check"' in saved_report
