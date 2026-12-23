"""任务 05：有限重试、指数退避和 deadline 策略。"""

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

Sleep = Callable[[float], Awaitable[None]]
Random = Callable[[], float]


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """普通 JSON 请求的有限重试策略；max_retries 不包含首次请求。"""

    max_retries: int = 2
    base_delay: float = 0.5
    max_delay: float = 8.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if self.base_delay <= 0 or self.max_delay <= 0:
            raise ValueError("retry delays must be greater than 0")
        if self.base_delay > self.max_delay:
            raise ValueError("base_delay must not exceed max_delay")

    def should_retry(self, response: httpx.Response, retry_count: int) -> bool:
        """仅重试明确的临时故障，并服从服务端禁止重试指令。"""

        if retry_count >= self.max_retries:
            return False
        if response.headers.get("x-should-retry", "").lower() == "false":
            return False
        return response.status_code in {429, 503}

    def delay(self, response: httpx.Response, retry_count: int, random_value: float) -> float:
        """优先使用服务端延迟，否则计算带 jitter 的指数退避。"""

        retry_after_ms = response.headers.get("retry-after-ms")
        if retry_after_ms is not None:
            try:
                return min(max(float(retry_after_ms) / 1000, 0), self.max_delay)
            except ValueError:
                pass
        retry_after = response.headers.get("retry-after")
        if retry_after is not None:
            try:
                return min(max(float(retry_after), 0), self.max_delay)
            except ValueError:
                # HTTP date 需要时钟解析；本练习退回指数退避。
                pass
        # jitter 可避免多个客户端在同一时刻再次请求而形成“惊群”。
        exponential = self.base_delay * (2**retry_count)
        jitter = 0.75 + 0.25 * min(max(random_value, 0), 1)
        return min(exponential * jitter, self.max_delay)


async def default_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


def default_random() -> float:
    return random.random()
