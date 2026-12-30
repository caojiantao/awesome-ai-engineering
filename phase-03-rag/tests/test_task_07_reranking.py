from pathlib import Path

import pytest

from ai_engineering_phase_03.task_01_retrieval import Chunk, evaluate, ingest
from ai_engineering_phase_03.task_07_reranking import rerank


def test_reranking_changes_order_not_candidate_pool() -> None:
    datasets = Path(__file__).resolve().parents[1] / "datasets"
    chunks = ingest(datasets / "corpus")
    correct = next(chunk for chunk in chunks if chunk.document_id == "account.txt")
    distractor = next(chunk for chunk in chunks if chunk.document_id == "travel.txt")

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        # 固定分数只验证排序行为，不声称真实重排模型能取得同样收益。
        assert pairs == [("忘了口令怎么办？", distractor.text), ("忘了口令怎么办？", correct.text)]
        return [0.2, 0.9]

    assert rerank("忘了口令怎么办？", (distractor, correct), score_pairs=score_pairs, k=1) == (
        correct,
    )
    dataset = datasets / "retrieval_v1.json"
    # 首阶段只交出报销片段时，即使打很高的分，账号证据也无法凭空出现。
    result = evaluate(
        chunks,
        dataset,
        k=1,
        search=lambda query, k: rerank(query, (distractor,), score_pairs=lambda pairs: [9], k=k),
    )
    assert result["recall_at_k"] == 0.25


def test_ties_keep_first_stage_order() -> None:
    chunks = (Chunk("b.txt", 1, "B"), Chunk("a.txt", 1, "A"))
    assert rerank("问题", chunks, score_pairs=lambda pairs: [1, 1], k=2) == chunks


def test_no_candidates_skips_scoring() -> None:
    def unexpected(pairs: list[tuple[str, str]]) -> list[float]:
        pytest.fail("no candidates to score")

    assert rerank("问题", (), score_pairs=unexpected, k=3) == ()


@pytest.mark.parametrize("scores", [[], [float("nan")]])
def test_rejects_invalid_scores(scores: list[float]) -> None:
    with pytest.raises(ValueError, match="finite score"):
        rerank("问题", (Chunk("a.txt", 1, "A"),), score_pairs=lambda pairs: scores, k=1)
