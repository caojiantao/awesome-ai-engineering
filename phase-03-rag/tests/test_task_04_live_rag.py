import json

import httpx
import pytest

from ai_engineering_phase_03 import task_04_live_rag
from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_02_semantic import SemanticIndex
from ai_engineering_phase_03.task_03_grounded_answer import answer_question


def test_search_to_responses_to_source() -> None:
    chunk = Chunk("account.txt", 1, "可通过注册邮箱重置密码。")
    index = SemanticIndex.build((chunk,), lambda texts: [[1.0] for _ in texts])

    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.test/v1/responses"
        assert request.headers["Authorization"] == "Bearer test"
        body = json.loads(request.content)
        assert body["model"] == "example-model"
        assert '"S1": "可通过注册邮箱重置密码。"' in body["input"]
        payload = {
            "status": "completed",
            "id": "resp-test",
            "model": "example-model",
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({"answer": "用注册邮箱重置。", "citations": ["S1"]}),
                        }
                    ],
                }
            ],
        }
        return httpx.Response(200, json=payload)

    result = answer_question(
        "忘了口令怎么办？",
        search=index.search,
        generate=lambda prompt: task_04_live_rag.generate_response(
            prompt,
            base_url="https://example.test/v1",
            api_key="test",
            model="example-model",
            http_transport=httpx.MockTransport(handle),
        ),
    )
    assert result.answer == "用注册邮箱重置。"
    assert result.sources == (chunk,)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"status": "incomplete"}, "completed"),
        ({"output": [{"type": "message", "content": [{"type": "refusal"}]}]}, "refused"),
        ({"output": []}, "contain text"),
    ],
)
def test_unusable_responses_are_rejected(payload: object, message: str) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(ValueError, match=message):
        task_04_live_rag.generate_response(
            "question",
            base_url="https://example.test/v1",
            api_key="test",
            model="example-model",
            http_transport=transport,
        )
