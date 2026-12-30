import pytest

from ai_engineering_phase_03.task_14_recursive_chunking import recursive_chunk_text


def test_recursive_chunking_prefers_newlines_and_keeps_offsets() -> None:
    text = "第一行。\n第二行。\n第三行。\n第四行。"
    chunks = recursive_chunk_text(
        "guide.txt",
        text,
        max_chars=12,
        overlap_chars=2,
        separators=("\n", "。", " ", ""),
    )
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 12 for chunk in chunks)
    assert all(text[chunk.start_char :].startswith(chunk.text) for chunk in chunks)
    assert chunks[0].text.startswith("第一行。\n")


def test_recursive_chunking_falls_back_to_hard_split() -> None:
    chunks = recursive_chunk_text(
        "long.txt",
        "甲" * 31,
        max_chars=8,
        overlap_chars=2,
        separators=("\n\n", "\n", ""),
    )
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 8 for chunk in chunks)
    assert all("甲" in chunk.text for chunk in chunks)


def test_recursive_chunking_requires_hard_split_fallback() -> None:
    with pytest.raises(ValueError, match="final separator"):
        recursive_chunk_text(
            "doc.txt", "内容很长", max_chars=2, overlap_chars=0, separators=("\n",)
        )
