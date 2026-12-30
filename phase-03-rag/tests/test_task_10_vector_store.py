import sqlite3
from contextlib import closing
from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_10_vector_store import SQLiteVectorStore, sync_store_from_corpus


def test_restart_reuses_vectors_and_sync_updates_only_changes(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "account.txt"
    source.write_text("忘记密码可重置\n链接半小时失效\n", encoding="utf-8")
    database = tmp_path / "rag.sqlite"
    batches: list[list[str]] = []

    def embed(texts: list[str]) -> list[list[float]]:
        batches.append(texts)
        return [[float(len(text)), 1.0] for text in texts]

    with closing(sqlite3.connect(database)) as connection:
        store = SQLiteVectorStore(connection)
        assert sync_store_from_corpus(store, corpus, embed) == 2
        assert batches == [["忘记密码可重置", "链接半小时失效"]]

    # 新连接模拟进程重启；原文与向量都能恢复，不触发文档重嵌入。
    with closing(sqlite3.connect(database)) as connection:
        store = SQLiteVectorStore(connection)

        def query_embed(texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        index = store.index(query_embed)
        assert index.search("密码", 1)[0].document_id == "account.txt"
        assert sync_store_from_corpus(store, corpus, embed) == 0
        assert len(batches) == 1

        source.write_text("忘记密码可重置\n新规则\n", encoding="utf-8")
        assert sync_store_from_corpus(store, corpus, embed) == 1
        assert batches[-1] == ["新规则"]
        assert store.index(query_embed).chunks == (
            Chunk("account.txt", 1, "忘记密码可重置"),
            Chunk("account.txt", 2, "新规则"),
        )

        source.unlink()
        assert sync_store_from_corpus(store, corpus, embed) == 0
        assert connection.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 0
