import pytest

from ai_engineering_phase_03.task_13_ingestion import TextChunk
from ai_engineering_phase_03.task_15_chunking_evaluation import compare, first_evidence_rank


def test_requires_one_complete_span_from_the_correct_source() -> None:
    hits = (
        TextChunk("other.txt", 0, "甲乙丙丁"),
        TextChunk("policy.txt", 0, "甲乙"),
        TextChunk("policy.txt", 2, "丙丁"),
        TextChunk("policy.txt", 1, "乙丙"),
    )
    # 前三名只有错误来源或部分证据；第四名才完整覆盖 [1, 3)。
    assert first_evidence_rank(hits[:3], "policy.txt", 1, 3) is None
    assert first_evidence_rank(hits, "policy.txt", 1, 3) == 4


def embed(texts: list[str]) -> list[list[float]]:
    return [[0.0, 1.0] if "密码" in text else [1.0, 0.0] for text in texts]


def test_compares_both_strategies_with_the_same_query() -> None:
    report = compare(
        {"account.txt": "重置密码。", "travel.txt": "及时报销。"},
        [{"id": "reset", "source": "account.txt", "question": "密码忘了", "evidence": "重置密码"}],
        embed,
        embed,
        max_chars=8,
        overlap_chars=0,
        k=1,
    )
    expected = {
        "chunk_count": 2,
        "indexed_chars": 10,
        "recall_at_k": 1,
        "mrr_at_k": 1,
        "cases": [{"id": "reset", "evidence_in_index": True, "first_evidence_rank": 1}],
    }
    assert report["window"] == report["recursive"] == expected


def test_rejects_ambiguous_evidence() -> None:
    with pytest.raises(ValueError, match="exactly once"):
        compare(
            {"account.txt": "密码密码"},
            [{"id": "reset", "source": "account.txt", "question": "忘了密码", "evidence": "密码"}],
            embed,
            embed,
            max_chars=8,
            overlap_chars=0,
            k=1,
        )
