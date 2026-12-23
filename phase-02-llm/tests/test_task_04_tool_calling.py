import json

import httpx
import pytest
from helpers import response_payload
from pydantic import BaseModel, ConfigDict

from ai_engineering_phase_02.task_04_tool_calling import (
    FunctionTool,
    ToolArgumentsError,
    ToolCallingClient,
    ToolDeadlineExceededError,
    ToolExecutionError,
    ToolLimitExceededError,
    ToolTimeoutError,
    UnknownToolError,
)
from ai_engineering_phase_02.transport import ResponsesTransport


class WeatherArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str


def tool_call_payload(
    *, name: str = "get_weather", arguments: str = '{"city":"上海"}'
) -> dict[str, object]:
    payload = response_payload()
    payload["output"] = [
        {
            "type": "function_call",
            "call_id": "call_123",
            "name": name,
            "arguments": arguments,
        }
    ]
    return payload


def final_payload() -> dict[str, object]:
    payload = response_payload()
    payload["output"] = [
        {"type": "message", "content": [{"type": "output_text", "text": "上海 25°C"}]}
    ]
    return payload


@pytest.mark.asyncio
async def test_tool_loop_executes_call_and_returns_final_text() -> None:
    requests: list[dict[str, object]] = []

    async def api_handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json=tool_call_payload() if len(requests) == 1 else final_payload()
        )

    async def get_weather(arguments: WeatherArguments) -> str:
        return json.dumps({"city": arguments.city, "temperature": 25}, ensure_ascii=False)

    tool = FunctionTool(
        name="get_weather",
        description="查询城市天气",
        arguments_model=WeatherArguments,
        handler=get_weather,
    )
    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(api_handler)
    ) as transport:
        result = await ToolCallingClient(transport, [tool]).run("上海天气如何？")

    assert result.text == "上海 25°C"
    tool_schemas = requests[0]["tools"]
    assert isinstance(tool_schemas, list)
    assert isinstance(tool_schemas[0], dict)
    assert tool_schemas[0]["strict"] is True
    second_input = requests[1]["input"]
    assert isinstance(second_input, list)
    assert second_input[-1] == {
        "type": "function_call_output",
        "call_id": "call_123",
        "output": '{"city": "上海", "temperature": 25}',
    }


async def weather_handler(arguments: WeatherArguments) -> str:
    return arguments.city


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "error_type"),
    [
        (tool_call_payload(name="delete_everything"), UnknownToolError),
        (tool_call_payload(arguments='{"unknown":true}'), ToolArgumentsError),
    ],
)
async def test_tool_loop_rejects_unknown_tool_or_invalid_arguments(
    payload: dict[str, object], error_type: type[Exception]
) -> None:
    async def api_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    tool = FunctionTool(
        name="get_weather",
        description="查询天气",
        arguments_model=WeatherArguments,
        handler=weather_handler,
    )
    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(api_handler)
    ) as transport:
        with pytest.raises(error_type):
            await ToolCallingClient(transport, [tool]).run("test")


@pytest.mark.asyncio
async def test_tool_loop_wraps_tool_failure() -> None:
    async def api_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=tool_call_payload())

    async def failing_handler(arguments: WeatherArguments) -> str:
        raise RuntimeError("service unavailable")

    tool = FunctionTool(
        name="get_weather",
        description="查询天气",
        arguments_model=WeatherArguments,
        handler=failing_handler,
    )
    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(api_handler)
    ) as transport:
        with pytest.raises(ToolExecutionError, match="service unavailable"):
            await ToolCallingClient(transport, [tool]).run("test")


@pytest.mark.asyncio
async def test_tool_loop_enforces_total_call_limit() -> None:
    async def api_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=tool_call_payload())

    tool = FunctionTool(
        name="get_weather",
        description="查询天气",
        arguments_model=WeatherArguments,
        handler=weather_handler,
    )
    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(api_handler)
    ) as transport:
        with pytest.raises(ToolLimitExceededError, match="limit exceeded"):
            await ToolCallingClient(transport, [tool], max_tool_calls=1).run("test")


@pytest.mark.asyncio
async def test_tool_loop_enforces_tool_timeout() -> None:
    import asyncio

    async def api_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=tool_call_payload())

    async def slow_handler(arguments: WeatherArguments) -> str:
        await asyncio.sleep(1)
        return arguments.city

    tool = FunctionTool(
        name="get_weather",
        description="查询天气",
        arguments_model=WeatherArguments,
        handler=slow_handler,
    )
    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(api_handler)
    ) as transport:
        with pytest.raises(ToolTimeoutError, match="exceeded"):
            await ToolCallingClient(transport, [tool], tool_timeout=0.001).run("test")


@pytest.mark.asyncio
async def test_tool_loop_enforces_task_deadline() -> None:
    import asyncio

    async def slow_api_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json=final_payload())

    tool = FunctionTool(
        name="get_weather",
        description="查询天气",
        arguments_model=WeatherArguments,
        handler=weather_handler,
    )
    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(slow_api_handler)
    ) as transport:
        with pytest.raises(ToolDeadlineExceededError, match="exceeded"):
            await ToolCallingClient(transport, [tool], task_timeout=0.001).run("test")
