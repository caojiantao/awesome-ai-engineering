"""任务 10：将持久化 chunk 与向量放入 SQLite，支持重启复用和增量同步。"""

import json
import sqlite3
from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_02_semantic import Embed, SemanticIndex
from ai_engineering_phase_03.task_08_chunk_store import sync_corpus


class SQLiteVectorStore:
    """学习用精确向量库；调用方负责数据库连接生命周期和查询向量生成。"""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS vectors ("
            "document_id TEXT NOT NULL, line INTEGER NOT NULL, text TEXT NOT NULL, "
            "vector TEXT NOT NULL, PRIMARY KEY (document_id, line))"
        )

    def sync(self, chunks: tuple[Chunk, ...], embed_documents: Embed) -> int:
        """只为新增或文本变化的 chunk 生成向量，删除旧行向量。"""
        current_rows = self.connection.execute(
            "SELECT document_id, line, text FROM vectors"
        ).fetchall()
        current = {(doc, line): text for doc, line, text in current_rows}
        desired = {(chunk.document_id, chunk.line): chunk.text for chunk in chunks}
        changed = {key: text for key, text in desired.items() if current.get(key) != text}
        # 先批量推理再开事务；模型失败时不删除任何已有向量。
        vectors = embed_documents(list(changed.values())) if changed else []
        if len(vectors) != len(changed):
            raise ValueError("embedding count does not match changed chunks")
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        with connection:
            stale = current.keys() - desired.keys()
            connection.executemany("DELETE FROM vectors WHERE document_id = ? AND line = ?", stale)
            for ((doc, line), text), vector in zip(changed.items(), vectors, strict=True):
                connection.execute(
                    "INSERT INTO vectors VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (document_id, line) DO UPDATE SET "
                    "text=excluded.text, vector=excluded.vector",
                    (doc, line, text, json.dumps([float(value) for value in vector])),
                )
        return len(changed)

    def index(self, embed_query: Embed) -> SemanticIndex:
        """从 SQLite 恢复索引向量；空库交给调用方先执行 sync。"""
        rows = self.connection.execute(
            "SELECT document_id, line, text, vector FROM vectors ORDER BY document_id, line"
        ).fetchall()
        if not rows:
            raise ValueError("vector store is empty; sync chunks before querying")
        chunks = tuple(Chunk(doc, line, text) for doc, line, text, _ in rows)
        vectors = tuple(tuple(float(value) for value in json.loads(raw)) for _, _, _, raw in rows)
        if any(not vector for vector in vectors) or len({len(vector) for vector in vectors}) != 1:
            raise ValueError("stored embedding dimensions are inconsistent")
        return SemanticIndex(chunks, vectors, embed_query)


def sync_store_from_corpus(store: SQLiteVectorStore, corpus: Path, embed_documents: Embed) -> int:
    """先同步 chunk 表，再增量同步向量表。"""
    sync_corpus(store.connection, corpus)
    chunks = tuple(
        Chunk(doc, line, text)
        for doc, line, text in store.connection.execute(
            "SELECT document_id, line, text FROM chunks ORDER BY document_id, line"
        )
    )
    return store.sync(chunks, embed_documents)
