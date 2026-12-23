import asyncio

import httpx
import pytest

from ai_engineering_phase_01.task_03_fastapi_boundary import create_app


async def uppercase_handler(payload: str) -> str:
    """测试用真实异步 handler，不使用 Mock 隐藏调用行为。"""

    if payload == "fail":
        raise RuntimeError("processing failed")
    return payload.upper()


def request(method: str, path: str, *, json: object | None = None) -> httpx.Response:
    """通过 ASGI transport 调用应用，不启动真实网络端口。"""

    async def send() -> httpx.Response:
        app = create_app(uppercase_handler, max_concurrency=2)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, json=json)

    return asyncio.run(send())


def test_process_batch_returns_success_and_failure() -> None:
    response = request(
        "POST",
        "/batches/process",
        json={
            "batch_id": "batch-1",
            "items": [
                {"item_id": "item-1", "payload": "hello"},
                {"item_id": "item-2", "payload": "fail"},
            ],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "batch_id": "batch-1",
        "results": [
            {
                "item_id": "item-1",
                "status": "succeeded",
                "value": "HELLO",
                "error": None,
            },
            {
                "item_id": "item-2",
                "status": "failed",
                "value": None,
                "error": "RuntimeError: processing failed",
            },
        ],
    }


@pytest.mark.parametrize(
    "body",
    [
        {"batch_id": "", "items": [{"item_id": "item-1", "payload": "hello"}]},
        {"batch_id": "batch-1", "items": []},
        {"batch_id": "batch-1", "items": [{"item_id": " ", "payload": "hello"}]},
        {"batch_id": "batch-1", "items": [{"item_id": "item-1", "payload": " "}]},
        {
            "batch_id": "batch-1",
            "items": [
                {"item_id": "same", "payload": "one"},
                {"item_id": "same", "payload": "two"},
            ],
        },
    ],
)
def test_request_validation_returns_422(body: dict[str, object]) -> None:
    response = request("POST", "/batches/process", json=body)

    # FastAPI 将 Pydantic 输入校验错误统一映射为 422，并返回结构化错误详情。
    assert response.status_code == 422
    assert response.json()["detail"]


def test_openapi_contains_batch_endpoint() -> None:
    response = request("GET", "/openapi.json")

    assert response.status_code == 200
    assert "/batches/process" in response.json()["paths"]
