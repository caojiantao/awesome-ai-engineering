import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from ai_engineering_phase_03.task_01_retrieval import Chunk, retrieve
from ai_engineering_phase_03.task_08_chunk_store import load_chunks, sync_corpus


def test_sync_persists_changes_and_removes_stale_chunks(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    policy = corpus / "policy.txt"
    policy.write_text("旧差旅规定\n旧报销说明\n", encoding="utf-8")
    database = tmp_path / "chunks.sqlite"

    with closing(sqlite3.connect(database)) as connection:
        sync_corpus(connection, corpus)
        changes = connection.total_changes
        sync_corpus(connection, corpus)
        assert connection.total_changes == changes

    with closing(sqlite3.connect(database)) as connection:
        assert len(load_chunks(connection)) == 2
        policy.write_text("新会议室规定\n", encoding="utf-8")
        sync_corpus(connection, corpus)
        chunks = load_chunks(connection)
        assert chunks == (Chunk("policy.txt", 1, "新会议室规定"),)
        assert retrieve(chunks, "报销", k=1) == ()
        assert retrieve(chunks, "会议室", k=1) == chunks

        with pytest.raises(ValueError, match="does not exist"):
            sync_corpus(connection, corpus / "typo")
        assert load_chunks(connection) == chunks

        policy.unlink()
        sync_corpus(connection, corpus)
        assert load_chunks(connection) == ()
