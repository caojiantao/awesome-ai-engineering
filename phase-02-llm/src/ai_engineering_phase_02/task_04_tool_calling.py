"""任务 04：手写 Function Calling 执行循环。"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from ai_engineering_phase_02.models import LLMResponseError, TextResponse
from ai_engineering_phase_02.task_01_text_generation import parse_text_response
from ai_engineering_phase_02.transport import ResponsesTransport


class ToolLoopError(Exception):
    """工具执行循环无法安全继续。"""


class UnknownToolError(ToolLoopError):
    """模型请求了未注册工具。"""


class ToolArgumentsError(ToolLoopError):
    """模型生成的工具参数不是合法 JSON，或不满足参数模型。"""


class ToolExecutionError(ToolLoopError):
    """已注册工具执行失败。"""


class ToolLimitExceededError(ToolLoopError):
    """整个任务请求的工具调用数量超过安全上限。"""


class ToolTimeoutError(ToolLoopError):
    """单次工具执行超过允许时间。"""


class ToolDeadlineExceededError(ToolLoopError):
    """整个工具任务超过总时限。"""


@dataclass(frozen=True, slots=True)
class FunctionCall:
    """从模型响应中提取出的函数调用请求。"""

    call_id: str
    name: str
    arguments: str


class FunctionTool[T: BaseModel]:
    """把 Pydantic 参数模型、工具说明和异步实现绑定在一起。"""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        arguments_model: type[T],
        handler: Callable[[T], Awaitable[str]],
    ) -> None:
        if not name.strip():
            raise ValueError("tool name must not be empty")
        if not description.strip():
            raise ValueError("tool description must not be empty")
        self.name = name
        self.description = description
        self.arguments_model = arguments_model
        self._handler = handler

    def api_schema(self) -> dict[str, Any]:
        """生成 Responses API 的严格 function tool 定义。"""

        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.arguments_model.model_json_schema(),
            "strict": True,
        }

    async def execute(self, raw_arguments: str) -> str:
        """先校验模型参数，再调用本地实现。"""

        try:
            # 模型输出始终视为不可信输入，不能绕过参数模型直接调用本地函数。
            arguments = self.arguments_model.model_validate_json(raw_arguments)
        except ValidationError as exc:
            raise ToolArgumentsError(f"invalid arguments for tool {self.name}") from exc
        try:
            return await self._handler(arguments)
        except Exception as exc:
            raise ToolExecutionError(f"tool {self.name} failed: {exc}") from exc


class ToolCallingClient:
    """在模型请求和本地工具执行之间循环，直到模型返回最终文本。"""

    def __init__(
        self,
        transport: ResponsesTransport,
        tools: list[FunctionTool[Any]],
        *,
        max_tool_calls: int = 8,
        tool_timeout: float = 10.0,
        task_timeout: float = 60.0,
    ) -> None:
        if not tools:
            raise ValueError("at least one tool is required")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1")
        if tool_timeout <= 0 or task_timeout <= 0:
            raise ValueError("tool and task timeouts must be greater than 0")

        registry = {tool.name: tool for tool in tools}
        if len(registry) != len(tools):
            raise ValueError("tool names must be unique")

        self._transport = transport
        self._tools = registry
        self._tool_schemas = [tool.api_schema() for tool in tools]
        self._max_tool_calls = max_tool_calls
        self._tool_timeout = tool_timeout
        self._task_timeout = task_timeout

    async def run(self, prompt: str) -> TextResponse:
        """执行完整工具循环；未知工具和失败工具默认终止，不自动放大权限。"""

        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        try:
            async with asyncio.timeout(self._task_timeout):
                return await self._run_loop(prompt)
        except TimeoutError as exc:
            raise ToolDeadlineExceededError(
                f"tool task exceeded {self._task_timeout} seconds"
            ) from exc

    async def _run_loop(self, prompt: str) -> TextResponse:
        """内部循环由 run() 的整体 deadline 包裹。"""

        input_items: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        tool_call_count = 0

        while True:
            # 每一轮都把累积的对话项发给模型，由应用而非模型掌控循环与执行预算。
            payload = await self._transport.post_json(
                {
                    "model": self._transport.model,
                    "tools": self._tool_schemas,
                    "input": input_items,
                }
            )
            output_items = _parse_output_items(payload)
            calls = _parse_function_calls(output_items)
            if not calls:
                return parse_text_response(payload)

            # 必须把模型原始 function_call 放回下一轮输入，模型才能关联上下文。
            input_items.extend(output_items)
            for call in calls:
                tool_call_count += 1
                if tool_call_count > self._max_tool_calls:
                    raise ToolLimitExceededError(
                        f"tool call limit exceeded: {self._max_tool_calls}"
                    )
                tool = self._tools.get(call.name)
                if tool is None:
                    # 工具注册表就是能力 allowlist；模型仅能建议调用，不能自行扩大权限。
                    raise UnknownToolError(f"model requested unknown tool: {call.name}")
                try:
                    async with asyncio.timeout(self._tool_timeout):
                        result = await tool.execute(call.arguments)
                except TimeoutError as exc:
                    raise ToolTimeoutError(
                        f"tool {call.name} exceeded {self._tool_timeout} seconds"
                    ) from exc
                input_items.append(
                    {
                        "type": "function_call_output",
                        # call_id 将执行结果与模型之前提出的具体调用关联起来。
                        "call_id": call.call_id,
                        "output": result,
                    }
                )


def _parse_output_items(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, Mapping):
        raise LLMResponseError("response JSON must be an object")
    output = payload.get("output")
    if not isinstance(output, list) or not all(isinstance(item, dict) for item in output):
        raise LLMResponseError("response output must be a list of objects")
    return output


def _parse_function_calls(output_items: list[dict[str, Any]]) -> list[FunctionCall]:
    calls: list[FunctionCall] = []
    for item in output_items:
        if item.get("type") != "function_call":
            continue
        call_id = item.get("call_id")
        name = item.get("name")
        arguments = item.get("arguments")
        # 逐项判断能让 mypy 将三个变量分别收窄为 str；all(...) 无法提供这种证明。
        if (
            not isinstance(call_id, str)
            or not isinstance(name, str)
            or not isinstance(arguments, str)
        ):
            raise LLMResponseError("function call fields must be strings")
        calls.append(FunctionCall(call_id, name, arguments))
    return calls
