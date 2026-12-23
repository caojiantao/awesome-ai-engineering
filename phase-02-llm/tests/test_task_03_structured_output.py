import json

import httpx
import pytest
from helpers import response_payload
from pydantic import BaseModel, ConfigDict, Field

from ai_engineering_phase_02.models import (
    LLMIncompleteError,
    LLMRefusalError,
    LLMResponseError,
)
from ai_engineering_phase_02.task_03_structured_output import StructuredOutputClient
from ai_engineering_phase_02.transport import ResponsesTransport


class Sentiment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float = Field(ge=0, le=1)


def structured_payload(text: str) -> dict[str, object]:
    payload = response_payload()
    payload["status"] = "completed"
    payload["output"] = [{"type": "message", "content": [{"type": "output_text", "text": text}]}]
    return payload


@pytest.mark.asyncio
async def test_generate_sends_schema_and_validates_output() -> None:
    captured_request: httpx.Request | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_request
        captured_request = request
        return httpx.Response(
            200, json=structured_payload('{"label":"positive","confidence":0.95}')
        )

    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(handler)
    ) as transport:
        result = await StructuredOutputClient(transport).generate(
            "classify", schema_name="sentiment", response_model=Sentiment
        )

    assert captured_request is not None
    request_json = json.loads(captured_request.content)
    assert request_json["text"]["format"]["strict"] is True
    assert request_json["text"]["format"]["schema"]["additionalProperties"] is False
    assert result.data == Sentiment(label="positive", confidence=0.95)


@pytest.mark.asyncio
async def test_generate_rejects_semantically_invalid_json() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=structured_payload('{"label":"positive","confidence":1.5}'))

    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(handler)
    ) as transport:
        with pytest.raises(LLMResponseError, match="Pydantic validation"):
            await StructuredOutputClient(transport).generate(
                "classify", schema_name="sentiment", response_model=Sentiment
            )


@pytest.mark.asyncio
async def test_generate_reports_refusal() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = structured_payload("unused")
        payload["output"] = [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]
        return httpx.Response(200, json=payload)

    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(handler)
    ) as transport:
        with pytest.raises(LLMRefusalError, match="no"):
            await StructuredOutputClient(transport).generate(
                "classify", schema_name="sentiment", response_model=Sentiment
            )


@pytest.mark.asyncio
async def test_generate_reports_incomplete_response() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = response_payload()
        payload["status"] = "incomplete"
        payload["incomplete_details"] = {"reason": "max_output_tokens"}
        return httpx.Response(200, json=payload)

    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(handler)
    ) as transport:
        with pytest.raises(LLMIncompleteError, match="max_output_tokens"):
            await StructuredOutputClient(transport).generate(
                "classify", schema_name="sentiment", response_model=Sentiment
            )
