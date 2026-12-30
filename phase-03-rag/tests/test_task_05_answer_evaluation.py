from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_03_grounded_answer import GroundedAnswer
from ai_engineering_phase_03.task_05_answer_evaluation import evaluate_answers


def test_counts_grounded_answer_abstention_and_errors_separately() -> None:
    dataset = Path(__file__).resolve().parents[1] / "datasets" / "answers_v1.json"
    responses = iter(
        (
            GroundedAnswer("通过注册邮箱重置密码。", (Chunk("account.txt", 1, "证据"),)),
            GroundedAnswer("三十分钟。", (Chunk("account.txt", 1, "错行"),)),
            GroundedAnswer("只需电子发票。", (Chunk("travel.txt", 2, "证据"),)),
            GroundedAnswer(None),
        )
    )

    def ask(question: str) -> GroundedAnswer:
        if "多少钱" in question:
            raise ValueError("invalid model output")
        return next(responses)

    report = evaluate_answers(dataset, ask)
    assert report["passed"] == 2
    assert report["errors"] == 1
    assert report["pass_rate"] == 0.4
    cases = report["cases"]
    assert isinstance(cases, list)
    assert cases[1]["missing_sources"] == [("account.txt", 2)]
    assert cases[2]["missing_terms"] == ["行程单"]
    assert cases[3]["status"] == "pass"
    assert cases[4]["status"] == "error"
