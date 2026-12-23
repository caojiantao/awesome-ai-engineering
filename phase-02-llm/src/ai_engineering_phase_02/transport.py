"""Responses API 各能力共享的 HTTP 基础设施。"""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx

from ai_engineering_phase_02.models import LLMHTTPError, LLMResponseError
from ai_engineering_phase_02.task_05_reliability import (
    Random,
    RetryPolicy,
    Sleep,
    default_random,
    default_sleep,
)


class ResponsesTransport:
    """集中管理认证、模型、连接池和通用 HTTP 错误。"""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Sleep = default_sleep,
        random_value: Random = default_random,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be greater than 0")

        self.model = model
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleep = sleep
        self._random_value = random_value
        # 一个 transport 生命周期内复用 AsyncClient，从而复用连接池，避免每次请求重新握手。
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    async def __aenter__(self) -> "ResponsesTransport":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """释放多个能力客户端共享的连接池。"""

        await self._client.aclose()

    async def post_json(self, body: Mapping[str, Any]) -> Any:
        """发送普通请求，统一检查 HTTP 状态并解析 JSON。"""

        retry_count = 0
        while True:
            response = await self._client.post("responses", json=body)
            if not self._retry_policy.should_retry(response, retry_count):
                break
            # sleep 与随机数均可注入，使退避策略能被快速、确定地单元测试。
            delay = self._retry_policy.delay(response, retry_count, self._random_value())
            retry_count += 1
            await self._sleep(delay)
        _raise_for_status(response)
        try:
            return response.json()
        except ValueError as exc:
            raise LLMResponseError("response body is not valid JSON") from exc

    @asynccontextmanager
    async def stream(self, body: Mapping[str, Any]) -> AsyncIterator[httpx.Response]:
        """打开流式响应；body 解析由具体能力客户端负责。"""

        # context manager 退出时负责关闭响应流，即使消费方中途抛异常也不会泄漏连接。
        async with self._client.stream("POST", "responses", json=body) as response:
            if not response.is_success:
                await response.aread()
                _raise_for_status(response)
            yield response


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    raise LLMHTTPError(response.status_code, _extract_error_message(response))


def _extract_error_message(response: httpx.Response) -> str:
    """尽量读取标准错误结构，失败时退回 HTTP reason phrase。"""

    try:
        payload: Any = response.json()
        message = payload.get("error", {}).get("message")
        if isinstance(message, str) and message:
            return message
    except (ValueError, AttributeError):
        pass
    return response.reason_phrase or "unknown error"
