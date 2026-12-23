import json

import httpx
import pytest
from helpers import ChunkedSSEStream

from ai_engineering_phase_02.models import LLMResponseError
from ai_engineering_phase_02.task_02_streaming import StreamingClient
from ai_engineering_phase_02.transport import ResponsesTransport


@pytest.mark.asyncio
async def test_stream_text_sends_stream_request_and_yields_deltas() -> None:
    captured_request: httpx.Request | None = None
    stream = ChunkedSSEStream(
        [
            b'data: {"type":"response.output_text.delta","delta":"Hel"}\n\n',
            b'data: {"type":"response.output_text.delta","delta":"lo"}\n\n',
            b'data: {"type":"response.completed"}\n\n',
        ]
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_request
        captured_request = request
        return httpx.Response(200, stream=stream)

    async with ResponsesTransport(
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    ) as transport:
        chunks = [chunk async for chunk in StreamingClient(transport).stream_text("hello")]

    assert captured_request is not None
    assert json.loads(captured_request.content)["stream"] is True
    assert chunks == ["Hel", "lo"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        'data: {"type":"error","message":"server overloaded"}\n\n',
        'data: {"type":"response.failed","response":{"error":{"message":"failed"}}}\n\n',
    ],
)
async def test_stream_text_maps_error_events(body: str) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body)

    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(handler)
    ) as transport:
        with pytest.raises(LLMResponseError, match="failed|overloaded"):
            _ = [chunk async for chunk in StreamingClient(transport).stream_text("hello")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('data: {"type":"response.output_text.delta","delta":"partial"}\n\n', "completed"),
        ("data: not-json\n\n", "not valid JSON"),
    ],
)
async def test_stream_text_rejects_incomplete_or_malformed_stream(body: str, message: str) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body)

    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(handler)
    ) as transport:
        with pytest.raises(LLMResponseError, match=message):
            _ = [chunk async for chunk in StreamingClient(transport).stream_text("hello")]
