import json

import pytest

from ai_engineering_phase_03.task_16_markdown_chunking import MarkdownChunk, chunk_markdown
from ai_engineering_phase_03.task_17_markdown_retrieval import MarkdownIndex
from ai_engineering_phase_03.task_18_markdown_answer import answer_markdown_question


def test_retrieves_markdown_and_restores_original_cited_source() -> None:
    text = "# 账号\n## 密码重置\n请通过注册邮箱申请。\n## 设备\n请绑定常用设备。"
    chunks = chunk_markdown("handbook.md", text)

    def embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "密码" in value else [0.0, 1.0] for value in texts]

    def generate(prompt: str) -> str:
        # 固定输出模拟模型只引用第二条，验证不会把所有候选都当作引用返回。
        payload = json.loads(prompt.split("\n", 1)[1])
        assert payload["evidence"]["S2"] == "账号 > 密码重置\n请通过注册邮箱申请。"
        return '{"answer":"通过注册邮箱申请。","citations":["S2"]}'

    index = MarkdownIndex.build(chunks, embed)
    result = answer_markdown_question("怎么申请重置？", search=index.search, generate=generate)
    assert result.answer == "通过注册邮箱申请。"
    assert result.sources == (chunks[0],)
    hit = result.sources[0]
    assert text[hit.start_char : hit.start_char + len(hit.text)] == hit.text


def test_empty_search_skips_generation() -> None:
    def search(question: str, k: int) -> tuple[MarkdownChunk, ...]:
        return ()

    def generate(prompt: str) -> str:
        pytest.fail("must not generate without candidates")

    result = answer_markdown_question("旧设备会退出吗？", search=search, generate=generate)
    assert result.answer is None
    assert result.sources == ()


@pytest.mark.parametrize("citation", [None, "S99"])
def test_abstention_or_invalid_reference(citation: str | None) -> None:
    def search(question: str, k: int) -> tuple[MarkdownChunk, ...]:
        return chunk_markdown("handbook.md", "# 账号\n请绑定常用设备。")

    def generate(prompt: str) -> str:
        if citation is None:
            return '{"answer":null,"citations":[]}'
        return json.dumps({"answer": "会", "citations": [citation]})

    if citation is not None:
        with pytest.raises(ValueError, match="retrieved sources"):
            answer_markdown_question("旧设备会退出吗？", search=search, generate=generate)
    else:
        result = answer_markdown_question("旧设备会退出吗？", search=search, generate=generate)
        assert result.answer is None
        assert result.sources == ()
