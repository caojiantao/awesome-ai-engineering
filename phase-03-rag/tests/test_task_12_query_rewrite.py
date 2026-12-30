from pathlib import Path

import pytest

from ai_engineering_phase_03.task_01_retrieval import Chunk, ingest
from ai_engineering_phase_03.task_12_query_rewrite import multi_query_search, rule_rewrite


def test_rule_rewrite_keeps_original_and_adds_domain_alias() -> None:
    assert rule_rewrite("忘了口令怎么办？") == ("忘了口令怎么办？", "忘了密码怎么办？")
    assert rule_rewrite("今天星期几？") == ("今天星期几？",)


def test_rewrite_can_recall_evidence_missed_by_original_lexical_query() -> None:
    chunks = ingest(Path(__file__).resolve().parents[1] / "datasets" / "corpus")
    account = next(chunk for chunk in chunks if chunk.document_id == "account.txt")

    def lexical(query: str, k: int) -> tuple[Chunk, ...]:
        # 模拟原问题未命中，而别名 query 命中账号证据。
        return (account,) if "密码" in query else ()

    hits = multi_query_search("忘了口令怎么办？", 1, search=lexical, rewrite=rule_rewrite)
    assert hits == (account,)


def test_rewriter_must_include_original_query() -> None:
    with pytest.raises(ValueError, match="original query"):
        multi_query_search("问题", 1, search=lambda q, k: (), rewrite=lambda q: ("改写",))
