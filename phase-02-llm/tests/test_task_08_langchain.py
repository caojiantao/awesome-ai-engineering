import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from ai_engineering_phase_02.task_03_structured_output import StructuredOutputClient
from ai_engineering_phase_02.task_08_langchain import LangChainStructuredOutputChain
from ai_engineering_phase_02.transport import ResponsesTransport


class SentimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float = Field(ge=0, le=1)


def _structured_payload(label: str = "positive") -> dict[str, object]:
    return {
        "id": "resp_123",
        "model": "test-model",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps({"label": label, "confidence": 0.9}),
                    }
                ],
            }
        ],
        "usage": {"input_tokens": 8, "output_tokens": 5, "total_tokens": 13},
    }


@pytest.mark.asyncio
async def test_chain_formats_prompt_and_reuses_native_structured_client() -> None:
    captured_body: dict[str, Any] | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(request.content)
        return httpx.Response(200, json=_structured_payload())

    async with ResponsesTransport(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    ) as transport:
        chain = LangChainStructuredOutputChain(
            StructuredOutputClient(transport),
            template="判断下面文本的情感：{text}",
            schema_name="sentiment_result",
            response_model=SentimentResult,
        )
        result = await chain.ainvoke({"text": "这个产品很好用"})

    assert captured_body is not None
    assert captured_body["input"] == "判断下面文本的情感：这个产品很好用"
    text_config = captured_body["text"]
    assert isinstance(text_config, dict)
    assert text_config["format"]["strict"] is True
    assert result.data.label == "positive"
    assert result.usage.total_tokens == 13


@pytest.mark.asyncio
@pytest.mark.parametrize("variables", [{}, {"text": "很好", "unused": "value"}])
async def test_chain_rejects_missing_or_unexpected_variables(
    variables: dict[str, object],
) -> None:
    async with ResponsesTransport(api_key="test-key", model="test-model") as transport:
        chain = LangChainStructuredOutputChain(
            StructuredOutputClient(transport),
            template="判断：{text}",
            schema_name="sentiment_result",
            response_model=SentimentResult,
        )
        with pytest.raises(ValueError, match="prompt variables mismatch"):
            await chain.ainvoke(variables)


@pytest.mark.asyncio
async def test_chain_batch_uses_framework_concurrency_limit() -> None:
    active_requests = 0
    peak_requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active_requests, peak_requests
        active_requests += 1
        peak_requests = max(peak_requests, active_requests)
        # 主动让出事件循环，确保并发限制可以在测试中被观察到。
        await asyncio.sleep(0)
        active_requests -= 1
        return httpx.Response(200, json=_structured_payload())

    async with ResponsesTransport(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    ) as transport:
        chain = LangChainStructuredOutputChain(
            StructuredOutputClient(transport),
            template="判断：{text}",
            schema_name="sentiment_result",
            response_model=SentimentResult,
        )
        results = await chain.abatch(
            [{"text": "很好"}, {"text": "很差"}, {"text": "一般"}],
            max_concurrency=2,
        )

    assert len(results) == 3
    assert peak_requests == 2
