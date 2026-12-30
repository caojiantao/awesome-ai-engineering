from pathlib import Path

import pytest

from ai_engineering_phase_03.task_01_retrieval import evaluate, ingest
from ai_engineering_phase_03.task_02_semantic import SemanticIndex

DATASETS = Path(__file__).resolve().parents[1] / "datasets"


def test_same_dataset_compares_lexical_and_semantic_search() -> None:
    chunks = ingest(DATASETS / "corpus")
    calls: list[list[str]] = []

    def fixture_embed(texts: list[str]) -> list[list[float]]:
        # 手工向量只验证检索和评分接线，不代表真实模型可以识别这些同义表达。
        calls.append(texts)
        return [
            [1, 0, 0] if "报销" in text else [0, 1, 0] if "预约" in text else [0, 0, 1]
            for text in texts
        ]

    index = SemanticIndex.build(chunks, fixture_embed)
    dataset = DATASETS / "retrieval_v1.json"
    assert evaluate(chunks, dataset, k=1)["recall_at_k"] == 0.75
    assert evaluate(chunks, dataset, k=1, search=index.search)["recall_at_k"] == 1.0
    assert [len(batch) for batch in calls] == [6, 1, 1, 1, 1]


def test_cosine_is_not_biased_toward_larger_vectors() -> None:
    chunks = ingest(DATASETS / "corpus")[:2]

    def embed(texts: list[str]) -> list[list[float]]:
        return [[100, 100], [2, 0]] if len(texts) == 2 else [[1, 0]]

    assert SemanticIndex.build(chunks, embed).search("query", 1) == (chunks[1],)


def test_zero_vectors_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        SemanticIndex.build(ingest(DATASETS / "corpus"), lambda texts: [[0] for _ in texts])
