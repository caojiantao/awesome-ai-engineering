"""任务 03：JSON Schema 结构化输出。"""

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from ai_engineering_phase_02.models import (
    LLMIncompleteError,
    LLMRefusalError,
    LLMResponseError,
    StructuredResponse,
    TextResponse,
)
from ai_engineering_phase_02.task_01_text_generation import parse_text_response
from ai_engineering_phase_02.transport import ResponsesTransport

StructuredT = TypeVar("StructuredT", bound=BaseModel)


class StructuredOutputClient:
    """请求严格 JSON Schema 输出，并执行客户端二次校验。"""

    def __init__(self, transport: ResponsesTransport) -> None:
        self._transport = transport

    async def generate(
        self,
        prompt: str,
        *,
        schema_name: str,
        response_model: type[StructuredT],
    ) -> StructuredResponse[StructuredT]:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not schema_name.strip():
            raise ValueError("schema_name must not be empty")

        payload = await self._transport.post_json(
            {
                "model": self._transport.model,
                "input": prompt,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "schema": response_model.model_json_schema(),
                        "strict": True,
                    }
                },
            }
        )
        metadata, text = _parse_structured_output(payload)
        try:
            # 服务端 strict schema 是第一道约束，本地校验是不可省略的信任边界。
            data = response_model.model_validate_json(text)
        except ValidationError as exc:
            raise LLMResponseError("structured output failed Pydantic validation") from exc
        return StructuredResponse(metadata.response_id, metadata.model, data, metadata.usage)


def _parse_structured_output(payload: Any) -> tuple[TextResponse, str]:
    """先区分完成、截断和拒绝，再复用普通文本响应解析。"""

    if not isinstance(payload, dict):
        raise LLMResponseError("response JSON must be an object")
    status = payload.get("status")
    if status == "incomplete":
        details = payload.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        suffix = f": {reason}" if isinstance(reason, str) and reason else ""
        raise LLMIncompleteError(f"structured response is incomplete{suffix}")
    if status != "completed":
        raise LLMResponseError("structured response status must be completed")

    # refusal 不是格式错误，而是模型明确拒绝；单独建模便于上层采取不同策略。
    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get("type") == "refusal":
                    refusal = part.get("refusal")
                    raise LLMRefusalError(
                        refusal if isinstance(refusal, str) else "model refused request"
                    )

    parsed = parse_text_response(payload)
    return parsed, parsed.text
