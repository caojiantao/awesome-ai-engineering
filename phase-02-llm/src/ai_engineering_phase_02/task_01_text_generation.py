"""任务 01：普通文本生成。"""

from typing import Any

from ai_engineering_phase_02.models import LLMResponseError, TextResponse, TokenUsage
from ai_engineering_phase_02.transport import ResponsesTransport


class TextGenerationClient:
    """发送非流式文本请求，并收窄为稳定的领域响应。"""

    def __init__(self, transport: ResponsesTransport) -> None:
        self._transport = transport

    async def generate(self, prompt: str) -> TextResponse:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        # 能力客户端只描述业务请求；认证、重试和连接池统一交给共享 transport。
        payload = await self._transport.post_json({"model": self._transport.model, "input": prompt})
        return parse_text_response(payload)


def parse_text_response(payload: Any) -> TextResponse:
    """从原始 Responses JSON 中提取文本和 usage，并拒绝静默缺失。"""

    try:
        response_id = payload["id"]
        model = payload["model"]
        usage = payload["usage"]
        # Responses API 的 output 可能混有工具调用等条目，这里只提取 message 中的文本片段。
        text_parts = [
            content["text"]
            for output in payload["output"]
            if output.get("type") == "message"
            for content in output.get("content", [])
            if content.get("type") == "output_text"
        ]
        if not text_parts:
            raise KeyError("output_text")
        if not isinstance(response_id, str) or not isinstance(model, str):
            raise TypeError("id and model must be strings")
        if not all(isinstance(part, str) for part in text_parts):
            raise TypeError("output text must be strings")
        token_usage = TokenUsage(
            input_tokens=int(usage["input_tokens"]),
            output_tokens=int(usage["output_tokens"]),
            total_tokens=int(usage["total_tokens"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        # HTTP 200 不等于业务响应可用：协议结构异常必须显式失败，不能返回空字符串掩盖问题。
        raise LLMResponseError("response JSON does not match the expected schema") from exc

    return TextResponse(response_id, model, "".join(text_parts), token_usage)
