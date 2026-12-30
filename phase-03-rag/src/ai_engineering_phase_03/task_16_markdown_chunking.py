"""任务 16：保留 Markdown 标题路径和原文偏移。"""

import re
from dataclasses import dataclass

from ai_engineering_phase_03.task_14_recursive_chunking import recursive_chunk_text

_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*)|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True, slots=True)
class MarkdownChunk:
    source: str
    start_char: int
    text: str
    headings: tuple[str, ...]


def chunk_markdown(
    source: str, text: str, *, max_chars: int = 240, overlap_chars: int = 40
) -> tuple[MarkdownChunk, ...]:
    """按 ATX 标题分章节，再对各章正文独立递归切片。"""
    if max_chars < 1 or not 0 <= overlap_chars < max_chars:
        raise ValueError("require max_chars > 0 and 0 <= overlap_chars < max_chars")

    chunks: list[MarkdownChunk] = []
    hierarchy: list[tuple[int, str]] = []
    section_start = 0
    offset = 0
    fence = ""

    def emit_section(end: int) -> None:
        headings = tuple(title for _, title in hierarchy)
        for chunk in recursive_chunk_text(
            source, text[section_start:end], max_chars=max_chars, overlap_chars=overlap_chars
        ):
            # 递归切片返回章节内偏移，叠加章节起点后才能回到整篇原文。
            chunks.append(
                MarkdownChunk(source, section_start + chunk.start_char, chunk.text, headings)
            )

    for raw_line in text.splitlines(keepends=True):
        line_start = offset
        offset += len(raw_line)
        line = raw_line.rstrip("\r\n")
        marker = _FENCE.fullmatch(line)
        if fence:
            # 围栏内的 # 是示例代码，不是标题；短围栏不能关闭较长围栏。
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
            continue
        heading = _HEADING.fullmatch(line)
        if heading is None:
            continue
        emit_section(line_start)
        level = len(heading[1])
        title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", heading[2] or "").strip()
        # 同级标题替换旧标题，返回上一级时一并移除旧的子标题。
        while hierarchy and hierarchy[-1][0] >= level:
            hierarchy.pop()
        hierarchy.append((level, title))
        section_start = offset

    emit_section(len(text))
    return tuple(chunks)
