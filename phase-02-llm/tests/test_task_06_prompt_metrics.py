import json
from decimal import Decimal

import httpx
import pytest
from helpers import response_payload

from ai_engineering_phase_02.models import TokenUsage
from ai_engineering_phase_02.task_06_prompt_metrics import (
    GenerationConfig,
    MeasuredTextGenerationClient,
    ModelPricing,
    PromptTemplate,
)
from ai_engineering_phase_02.transport import ResponsesTransport


def test_prompt_template_renders_exact_variables() -> None:
    prompt = PromptTemplate("sentiment", "v1", "判断 {text} 的情感，输出 {format}。")

    assert prompt.render({"text": "很好", "format": "positive/negative"}) == (
        "判断 很好 的情感，输出 positive/negative。"
    )


@pytest.mark.parametrize(
    "variables",
    [{"text": "很好"}, {"text": "很好", "format": "JSON", "language": "zh"}],
)
def test_prompt_template_rejects_variable_mismatch(variables: dict[str, object]) -> None:
    prompt = PromptTemplate("sentiment", "v1", "判断 {text} 的情感，输出 {format}。")

    with pytest.raises(ValueError, match="prompt variables mismatch"):
        prompt.render(variables)


def test_generation_config_validates_bounds() -> None:
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=2.1)
    with pytest.raises(ValueError, match="max_output_tokens"):
        GenerationConfig(max_output_tokens=0)
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=0)


def test_model_pricing_estimates_input_and_output_separately() -> None:
    pricing = ModelPricing(Decimal("2.50"), Decimal("10.00"))

    # 测试数据分别包含 5 个输入 token 和 2 个输出 token。
    estimate = pricing.estimate(TokenUsage(5, 2, 7))
    assert estimate == Decimal("0.0000325")


@pytest.mark.asyncio
async def test_measured_client_sends_parameters_and_records_metrics() -> None:
    captured_body: dict[str, object] | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(request.content)
        return httpx.Response(200, json=response_payload())

    clock_values = iter([10.0, 10.125])
    async with ResponsesTransport(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    ) as transport:
        client = MeasuredTextGenerationClient(
            transport,
            ModelPricing(Decimal("2.50"), Decimal("10.00")),
            clock=lambda: next(clock_values),
        )
        result = await client.generate(
            PromptTemplate("sentiment", "v2", "判断情感：{text}"),
            {"text": "很好"},
            GenerationConfig(temperature=0.2, max_output_tokens=64, top_p=0.9),
        )

    assert captured_body == {
        "model": "test-model",
        "input": "判断情感：很好",
        "temperature": 0.2,
        "max_output_tokens": 64,
        "top_p": 0.9,
    }
    assert result.response.text == "Hello world"
    assert result.metrics.prompt_name == "sentiment"
    assert result.metrics.prompt_version == "v2"
    assert result.metrics.latency_ms == pytest.approx(125.0)
    assert result.metrics.usage.total_tokens == 7
    assert result.metrics.estimated_cost == Decimal("0.0000325")
