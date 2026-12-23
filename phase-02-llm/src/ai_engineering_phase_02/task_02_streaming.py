"""任务 02：SSE 流式文本生成。"""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ai_engineering_phase_02.models import LLMResponseError
from ai_engineering_phase_02.transport import ResponsesTransport


class StreamingClient:
    """逐段返回文本，并验证流以 completed 事件正常结束。"""

    def __init__(self, transport: ResponsesTransport) -> None:
        self._transport = transport

    async def stream_text(self, prompt: str) -> AsyncIterator[str]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        async with self._transport.stream(
            {"model": self._transport.model, "input": prompt, "stream": True}
        ) as response:
            # HTTP 连接正常关闭仍可能是半截响应，因此必须等待协议层 completed 事件。
            completed = False
            async for payload in _iter_sse_json(response):
                event_type = payload.get("type")
                if event_type == "response.output_text.delta":
                    delta = payload.get("delta")
                    if not isinstance(delta, str):
                        raise LLMResponseError("stream text delta must be a string")
                    yield delta
                elif event_type == "response.completed":
                    completed = True
                elif event_type in {"error", "response.failed"}:
                    raise LLMResponseError(_extract_stream_error(payload))

            if not completed:
                raise LLMResponseError("stream ended before response.completed event")


async def _iter_sse_json(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """按空行切分 SSE 事件，并合并同一事件中的多个 data 行。"""

    data_lines: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if data_lines:
                yield _parse_sse_data("\n".join(data_lines))
                data_lines.clear()
            continue
        if line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").lstrip())
    # 某些服务端结束最后一个事件时不再发送空行，仍需处理缓冲区中的数据。
    if data_lines:
        yield _parse_sse_data("\n".join(data_lines))


def _parse_sse_data(data: str) -> dict[str, Any]:
    try:
        payload: Any = json.loads(data)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("stream event data is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise LLMResponseError("stream event data must be a JSON object")
    return payload


def _extract_stream_error(payload: dict[str, Any]) -> str:
    direct_message = payload.get("message")
    if isinstance(direct_message, str) and direct_message:
        return direct_message
    response = payload.get("response")
    if isinstance(response, dict):
        error = response.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message:
                return message
    return "stream reported an unknown error"
