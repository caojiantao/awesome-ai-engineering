import httpx
import pytest
from helpers import response_payload

from ai_engineering_phase_02.models import LLMHTTPError
from ai_engineering_phase_02.task_05_reliability import RetryPolicy
from ai_engineering_phase_02.transport import ResponsesTransport


@pytest.mark.asyncio
async def test_transport_retries_429_using_server_delay() -> None:
    attempts = 0
    delays: list[float] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"retry-after-ms": "250"},
                json={"error": {"message": "slow down"}},
            )
        return httpx.Response(200, json=response_payload())

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    async with ResponsesTransport(
        api_key="key",
        model="model",
        transport=httpx.MockTransport(handler),
        sleep=record_sleep,
    ) as transport:
        await transport.post_json({"input": "hello"})

    assert attempts == 2
    assert delays == [0.25]


@pytest.mark.asyncio
async def test_transport_stops_when_server_disables_retry() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            headers={"x-should-retry": "false"},
            json={"error": {"message": "quota exhausted"}},
        )

    async with ResponsesTransport(
        api_key="key", model="model", transport=httpx.MockTransport(handler)
    ) as transport:
        with pytest.raises(LLMHTTPError, match="quota exhausted"):
            await transport.post_json({"input": "hello"})

    assert attempts == 1


def test_retry_policy_uses_bounded_exponential_backoff() -> None:
    policy = RetryPolicy(max_retries=2, base_delay=1, max_delay=1.5)
    response = httpx.Response(503)

    assert policy.delay(response, retry_count=0, random_value=1) == 1
    assert policy.delay(response, retry_count=1, random_value=1) == 1.5
    assert not policy.should_retry(response, retry_count=2)
