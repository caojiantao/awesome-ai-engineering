"""任务 18：复用带引用的问答流程，返回可定位的 Markdown 原文。"""

from collections.abc import Callable
from dataclasses import dataclass

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_03_grounded_answer import answer_question
from ai_engineering_phase_03.task_16_markdown_chunking import MarkdownChunk
from ai_engineering_phase_03.task_17_markdown_retrieval import embedding_text


@dataclass(frozen=True, slots=True)
class MarkdownAnswer:
    answer: str | None
    sources: tuple[MarkdownChunk, ...] = ()


def answer_markdown_question(
    question: str,
    *,
    search: Callable[[str, int], tuple[MarkdownChunk, ...]],
    generate: Callable[[str], str],
    k: int = 3,
) -> MarkdownAnswer:
    hits: tuple[MarkdownChunk, ...] = ()

    def search_for_answer(query: str, limit: int) -> tuple[Chunk, ...]:
        nonlocal hits
        hits = search(query, limit)
        # 标题也提供给生成模型；line 只是本次请求的编号，不是原文行号。
        return tuple(
            Chunk(hit.source, number, embedding_text(hit))
            for number, hit in enumerate(hits, start=1)
        )

    result = answer_question(question, search=search_for_answer, generate=generate, k=k)
    # Task 03 已校验引用 ID；这里只从原始命中还原正文、章节和字符偏移。
    return MarkdownAnswer(result.answer, tuple(hits[source.line - 1] for source in result.sources))
