import json

import httpx
import pytest
from helpers import response_payload

from ai_engineering_phase_02.models import LLMHTTPError, LLMResponseError
from ai_engineering_phase_02.task_01_text_generation import TextGenerationClient
from ai_engineering_phase_02.transport import ResponsesTransport


@pytest.mark.asyncio
async def test_generate_sends_protocol_request_and_parses_response() -> None:
    captured_request: httpx.Request | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_request
        captured_request = request
        return httpx.Response(200, json=response_payload())

    async with ResponsesTransport(
        api_key="test-key",
        model="test-model",
        base_url="https://compatible.example/v1",
        transport=httpx.MockTransport(handler),
    ) as transport:
        result = await TextGenerationClient(transport).generate("Say hello")

    assert captured_request is not None
    assert captured_request.url == "https://compatible.example/v1/responses"
    assert captured_request.headers["authorization"] == "Bearer test-key"
    assert json.loads(captured_request.content) == {
        "model": "test-model",
        "input": "Say hello",
    }
    assert result.text == "Hello world"
    assert result.usage.total_tokens == 7


@pytest.mark.asyncio
async def test_generate_maps_provider_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limit exceeded"}})

    async with ResponsesTransport(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    ) as transport:
        with pytest.raises(LLMHTTPError) as error:
            await TextGenerationClient(transport).generate("hello")

    assert error.value.status_code == 429
    assert error.value.message == "rate limit exceeded"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json={"id": "resp_123", "output": [], "usage": {}}),
    ],
)
async def test_generate_rejects_invalid_success_response(response: httpx.Response) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return response

    async with ResponsesTransport(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    ) as transport:
        with pytest.raises(LLMResponseError):
            await TextGenerationClient(transport).generate("hello")


@pytest.mark.parametrize(
    ("api_key", "model", "timeout"),
    [("", "model", 30.0), ("key", "", 30.0), ("key", "model", 0.0)],
)
def test_transport_rejects_invalid_configuration(api_key: str, model: str, timeout: float) -> None:
    with pytest.raises(ValueError):
        ResponsesTransport(api_key=api_key, model=model, timeout=timeout)
