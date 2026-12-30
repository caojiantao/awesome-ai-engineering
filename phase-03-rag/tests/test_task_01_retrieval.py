import json
from pathlib import Path

import pytest

from ai_engineering_phase_03.task_01_retrieval import Chunk, evaluate, ingest, retrieve


def test_ingest_preserves_source_and_rebuilds_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "travel.txt"
    path.write_text("\n差旅报销\n", encoding="utf-8")
    expected = (Chunk("travel.txt", 2, "差旅报销"),)
    assert ingest(tmp_path) == ingest(tmp_path) == expected
    path.write_text("新规\n", encoding="utf-8")
    assert ingest(tmp_path) == (Chunk("travel.txt", 1, "新规"),)
    path.unlink()
    assert ingest(tmp_path) == ()


def test_retrieve_ties_and_no_matches() -> None:
    a, b = Chunk("a", 1, "预约会议"), Chunk("b", 1, "预约会议")
    assert retrieve((b, a), "预约", k=1) == (a,)
    assert retrieve((b, a), "天气", k=3) == ()
    with pytest.raises(ValueError, match="positive"):
        retrieve((a,), "预约", k=0)


def test_metrics_count_misses_and_deduplicate_documents(tmp_path: Path) -> None:
    dataset = tmp_path / "eval.json"
    dataset.write_text(
        json.dumps(
            {
                "cases": [
                    {"id": "hit", "query": "预约会议", "relevant_documents": ["b", "c"]},
                    {"id": "miss", "query": "天气预报", "relevant_documents": ["b"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    chunks = (
        Chunk("a", 1, "预约会议"),
        Chunk("b", 1, "预约会议"),
        Chunk("b", 2, "预约会议"),
        Chunk("c", 1, "预约"),
    )
    report = evaluate(chunks, dataset, k=3)
    assert report["recall_at_k"] == 0.25
    assert report["mrr_at_k"] == 0.25
