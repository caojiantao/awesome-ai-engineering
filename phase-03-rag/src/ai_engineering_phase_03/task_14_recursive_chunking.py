"""任务 14：按分隔符优先级递归切分纯文本。"""

from ai_engineering_phase_03.task_13_ingestion import TextChunk


def recursive_chunk_text(
    source: str,
    text: str,
    *,
    max_chars: int = 240,
    overlap_chars: int = 40,
    separators: tuple[str, ...] = ("\n\n", "\n", "。", "！", "？", ". ", " ", ""),
) -> tuple[TextChunk, ...]:
    """优先按段落、行、句子和空白切分；分隔符不足时递归到硬切。"""
    if max_chars < 1 or not 0 <= overlap_chars < max_chars:
        raise ValueError("require max_chars > 0 and 0 <= overlap_chars < max_chars")
    if not separators or separators[-1] != "":
        raise ValueError("the final separator must be an empty string for hard splitting")

    spans = _split_spans(text, 0, max_chars, separators)
    # 将相邻短段合并到预算内，减少每个句子单独成为小 chunk 的情况。
    groups: list[tuple[int, int]] = []
    group_start: int | None = None
    group_end = 0
    for start, end in spans:
        if group_start is not None and end - group_start > max_chars:
            groups.append((group_start, group_end))
            group_start = start
        elif group_start is None:
            group_start = start
        group_end = end
    if group_start is not None:
        groups.append((group_start, group_end))

    chunks: list[TextChunk] = []
    previous_end = 0
    for start, end in groups:
        if chunks and overlap_chars:
            # 复用前块尾部；若会超预算，向右收起点，重叠量因此可能小于目标。
            start = max(0, previous_end - overlap_chars)
            start = max(start, end - max_chars)
        raw = text[start:end]
        left_trim = len(raw) - len(raw.lstrip())
        body = raw.strip()
        if body:
            chunks.append(TextChunk(source, start + left_trim, body))
        previous_end = end
    return tuple(chunks)


def _split_spans(
    text: str, offset: int, max_chars: int, separators: tuple[str, ...]
) -> list[tuple[int, int]]:
    """用第一个可用分隔符切开超长文本，再递归处理仍超预算的部分。"""
    if not text:
        return []
    if len(text) <= max_chars:
        return [(offset, offset + len(text))]

    separator = separators[0]
    if separator == "":
        return [
            (offset + start, offset + min(start + max_chars, len(text)))
            for start in range(0, len(text), max_chars)
        ]

    pieces: list[tuple[int, int]] = []
    start = 0
    while True:
        found = text.find(separator, start)
        if found < 0:
            if start < len(text):
                pieces.append((start, len(text)))
            break
        end = found + len(separator)
        pieces.append((start, end))
        start = end
        if start == len(text):
            break

    # 当前分隔符不存在时尝试下一种；存在但某段过长时也继续递归细分该段。
    if len(pieces) <= 1 and len(separators) > 1:
        return _split_spans(text, offset, max_chars, separators[1:])
    result: list[tuple[int, int]] = []
    for start, end in pieces:
        result.extend(_split_spans(text[start:end], offset + start, max_chars, separators[1:]))
    return result
