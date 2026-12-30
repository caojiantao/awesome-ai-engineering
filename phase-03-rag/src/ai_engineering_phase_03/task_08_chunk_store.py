"""任务 08：用 SQLite 持久化切片，验证文档更新与删除。"""

import sqlite3
from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk, ingest


def sync_corpus(connection: sqlite3.Connection, corpus: Path) -> None:
    """以目录为准同步切片；已存在且未变化的行不重写。"""
    if not corpus.is_dir():
        raise ValueError(f"corpus directory does not exist: {corpus}")
    # 先完整读取语料；读取失败时不接触数据库，避免把旧快照误删。
    desired = {(chunk.document_id, chunk.line): chunk.text for chunk in ingest(corpus)}
    connection.execute(
        "CREATE TABLE IF NOT EXISTS chunks ("
        "document_id TEXT NOT NULL, line INTEGER NOT NULL, text TEXT NOT NULL, "
        "PRIMARY KEY (document_id, line))"
    )
    # 对账与写入放在一个事务里，其他连接不会看到只更新一半的语料。
    connection.execute("BEGIN IMMEDIATE")
    with connection:
        existing = {
            (chunk.document_id, chunk.line): chunk.text for chunk in load_chunks(connection)
        }
        connection.executemany(
            "DELETE FROM chunks WHERE document_id = ? AND line = ?",
            existing.keys() - desired.keys(),
        )
        connection.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?) "
            "ON CONFLICT (document_id, line) DO UPDATE SET text = excluded.text",
            (
                (doc, line, text)
                for (doc, line), text in desired.items()
                if existing.get((doc, line)) != text
            ),
        )


def load_chunks(connection: sqlite3.Connection) -> tuple[Chunk, ...]:
    """读出已同步的切片，可直接交给前面任务的检索函数。"""
    rows = connection.execute(
        "SELECT document_id, line, text FROM chunks ORDER BY document_id, line"
    )
    return tuple(Chunk(doc, line, text) for doc, line, text in rows)
