from pathlib import Path

import pytest

from ai_engineering_phase_03.task_13_ingestion import (
    chunk_text,
    ingest_text_files,
)


def test_chunking_respects_budget_overlap_and_reconstructable_offsets() -> None:
    text = "第一段说明内容。" * 8
    chunks = chunk_text("guide.txt", text, max_chars=20, overlap_chars=4)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 20 for chunk in chunks)
    assert all(chunk.source == "guide.txt" for chunk in chunks)
    assert all(text[chunk.start_char :].startswith(chunk.text) for chunk in chunks)
    assert chunks[0].start_char == 0


def test_long_sentence_hard_splits_and_empty_text_is_empty() -> None:
    chunks = chunk_text("long.txt", "甲" * 50, max_chars=12, overlap_chars=2)
    assert len(chunks) > 1
    assert max(map(lambda chunk: len(chunk.text), chunks)) <= 12
    assert chunk_text("empty.txt", "", max_chars=12, overlap_chars=2) == ()


def test_files_remain_separate_and_offsets_are_per_document(tmp_path: Path) -> None:
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_text("甲" * 30, encoding="utf-8")
    second.write_text("乙" * 30, encoding="utf-8")
    chunks = ingest_text_files((second, first), max_chars=10, overlap_chars=2)
    assert {chunk.source for chunk in chunks} == {"a.txt", "b.txt"}
    assert all(set(chunk.text) == {"甲"} for chunk in chunks if chunk.source == "a.txt")
    assert all(set(chunk.text) == {"乙"} for chunk in chunks if chunk.source == "b.txt")
    assert next(chunk for chunk in chunks if chunk.source == "b.txt").start_char == 0


@pytest.mark.parametrize("max_chars, overlap", [(0, 0), (5, 5), (5, -1)])
def test_invalid_chunk_settings_are_rejected(max_chars: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("doc.txt", "内容", max_chars=max_chars, overlap_chars=overlap)
