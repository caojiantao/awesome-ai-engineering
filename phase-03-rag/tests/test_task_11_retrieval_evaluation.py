from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_11_retrieval_evaluation import evaluate_retrieval, percentile


def test_evaluation_reports_evidence_rank_latency_and_excludes_abstentions() -> None:
    dataset = Path(__file__).resolve().parents[1] / "datasets" / "answers_v1.json"
    account = Chunk("account.txt", 1, "重置密码")
    wrong_line = Chunk("account.txt", 2, "其他账号说明")
    expiry = Chunk("account.txt", 2, "三十分钟")
    travel = Chunk("travel.txt", 2, "电子发票和行程单")
    count = 0

    def search(query: str, k: int) -> tuple[Chunk, ...]:
        nonlocal count
        count += 1
        if "口令" in query:
            return (wrong_line, account)
        if "报销" in query:
            return (travel,)
        if "链接" in query:
            return (expiry,)
        return (account,)

    report = evaluate_retrieval(dataset, search, k=3)
    assert report["answerable_cases"] == 3
    assert report["unanswerable_cases_excluded"] == 2
    assert report["evidence_recall_at_k"] == 1.0
    assert report["mrr_at_k"] == (0.5 + 1 + 1) / 3
    assert isinstance(report["retrieval_p95_ms"], float)
    assert report["retrieval_p95_ms"] >= 0
    assert count == 3
    rows = report["cases"]
    assert isinstance(rows, list)
    assert rows[0]["first_relevant_rank"] == 2


def test_nearest_rank_percentile() -> None:
    assert percentile([1, 2, 3, 4], 0.95) == 4
    assert percentile([8], 0.95) == 8
