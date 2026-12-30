import pytest

from ai_engineering_phase_03.task_16_markdown_chunking import chunk_markdown
from ai_engineering_phase_03.task_17_markdown_retrieval import MarkdownIndex, embedding_text


def test_title_context_is_indexed_but_search_returns_original_chunk() -> None:
    text = "# 账号\n## 密码重置\n请通过注册邮箱申请。\n# 差旅\n## 报销\n请通过注册邮箱申请。"
    chunks = chunk_markdown("handbook.md", text)
    calls: list[list[str]] = []
    queries: list[list[str]] = []

    def embed_documents(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        # 固定向量只验证标题是否进了向量输入，不代表真实模型效果。
        return [[1.0, 0.0] if "密码重置" in value else [0.0, 1.0] for value in texts]

    def embed_query(texts: list[str]) -> list[list[float]]:
        queries.append(texts)
        return [[1.0, 0.0]]

    index = MarkdownIndex.build(chunks, embed_documents, embed_query=embed_query)
    result = index.search("忘了密码怎么办？", k=1)
    assert calls == [["账号 > 密码重置\n请通过注册邮箱申请。", "差旅 > 报销\n请通过注册邮箱申请。"]]
    assert queries == [["忘了密码怎么办？"]]
    assert result == (chunks[0],)
    hit = result[0]
    assert hit.text == "请通过注册邮箱申请。"
    assert text[hit.start_char : hit.start_char + len(hit.text)] == hit.text


def test_untitled_text_is_not_prefixed() -> None:
    (chunk,) = chunk_markdown("handbook.md", "这是导言。")
    assert embedding_text(chunk) == "这是导言。"


def test_search_rejects_nonpositive_k() -> None:
    def embed(texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    index = MarkdownIndex.build(chunk_markdown("handbook.md", "正文"), embed)
    with pytest.raises(ValueError, match="k must be positive"):
        index.search("问题", k=0)
