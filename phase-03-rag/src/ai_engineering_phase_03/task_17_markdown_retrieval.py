"""任务 17：将 Markdown 标题路径用于检索，返回原文片段。"""

from dataclasses import dataclass

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_02_semantic import Embed, SemanticIndex
from ai_engineering_phase_03.task_16_markdown_chunking import MarkdownChunk


def embedding_text(chunk: MarkdownChunk) -> str:
    # 标题为短正文补充上下文，只参与文档向量化，不修改原文及其偏移。
    path = " > ".join(title for title in chunk.headings if title)
    return f"{path}\n{chunk.text}" if path else chunk.text


@dataclass(frozen=True, slots=True)
class MarkdownIndex:
    chunks: tuple[MarkdownChunk, ...]
    index: SemanticIndex

    @classmethod
    def build(
        cls,
        chunks: tuple[MarkdownChunk, ...],
        embed: Embed,
        *,
        embed_query: Embed | None = None,
    ) -> "MarkdownIndex":
        # 复用 Task 02；line 在这里只是映射回 MarkdownChunk 的内部编号。
        rows = tuple(
            Chunk(chunk.source, number, embedding_text(chunk))
            for number, chunk in enumerate(chunks, start=1)
        )
        return cls(chunks, SemanticIndex.build(rows, embed, embed_query=embed_query))

    def search(self, question: str, k: int) -> tuple[MarkdownChunk, ...]:
        hits = self.index.search(question, k)
        # 不返回拼了标题的向量输入，避免调用方把它误当作原文引用。
        return tuple(self.chunks[hit.line - 1] for hit in hits)
