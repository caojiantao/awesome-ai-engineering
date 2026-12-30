"""任务 13：纯文本加载与字符预算切片，不跨来源拼接。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TextChunk:
    """文本片段及其原文字符偏移；不与按行存储的 Task 01 Chunk 混淆。"""

    source: str
    start_char: int
    text: str


def chunk_text(
    source: str, text: str, *, max_chars: int = 240, overlap_chars: int = 40
) -> tuple[TextChunk, ...]:
    """按字符预算切文本，尽量保留句界，并记录每片段在原文中的起点。"""
    if max_chars < 1 or not 0 <= overlap_chars < max_chars:
        raise ValueError("require max_chars > 0 and 0 <= overlap_chars < max_chars")
    chunks: list[TextChunk] = []
    start = 0
    while start < len(text):
        hard_end = min(start + max_chars, len(text))
        end = hard_end
        if hard_end < len(text):
            # 只在窗口后半段找句末或空白；无边界时硬切，确保超长句也能前进。
            floor = start + max_chars // 2
            boundaries = [text.rfind(mark, floor, hard_end) for mark in "。！？.!?\n "]
            latest = max(boundaries)
            if latest >= floor:
                end = latest + 1
        raw = text[start:end]
        left_trim = len(raw) - len(raw.lstrip())
        body = raw.strip()
        if body:
            chunks.append(TextChunk(source, start + left_trim, body))
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap_chars)
        # 避免从英文单词中间开始重叠，中文可自然按字符窗口继续。
        while next_start < end and text[next_start - 1].isalnum() and text[next_start].isalnum():
            next_start += 1
        start = next_start
    return tuple(chunks)


def ingest_text_files(
    paths: tuple[Path, ...], *, max_chars: int = 240, overlap_chars: int = 40
) -> tuple[TextChunk, ...]:
    """逐文件读取 UTF-8 文本；每个 chunk 的 source 和偏移可追溯到原文件。"""
    chunks: list[TextChunk] = []
    for path in sorted(paths):
        # 逐文档切片而不先拼接，避免 chunk 意外包含两个文件的内容。
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(path.name, text, max_chars=max_chars, overlap_chars=overlap_chars))
    return tuple(chunks)
