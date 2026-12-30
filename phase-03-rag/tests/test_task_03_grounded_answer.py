from functools import partial
from pathlib import Path

import pytest

from ai_engineering_phase_03.task_01_retrieval import Chunk, ingest, retrieve
from ai_engineering_phase_03.task_03_grounded_answer import GroundedAnswer, answer_question


@pytest.mark.parametrize(
    "output", ['{"answer":"十个工作日","citations":["S99"]}', '{"answer":"十天","citations":[]}']
)
def test_rejects_unknown_or_missing_citations(output: str) -> None:
    with pytest.raises(ValueError, match="retrieved sources"):
        answer_question(
            "差旅报销时限？",
            search=lambda question, k: (Chunk("travel.txt", 1, "十个工作日"),),
            generate=lambda prompt: output,
        )


def test_links_answer_to_original_file_and_line() -> None:
    chunks = ingest(Path(__file__).resolve().parents[1] / "datasets" / "corpus")
    lexical = partial(retrieve, chunks)

    def generate(prompt: str) -> str:
        assert '"S1": "差旅报销须在返程后十个工作日内提交。"' in prompt
        return '{"answer":"返程后十个工作日内。","citations":["S1"]}'

    result = answer_question(
        "差旅报销须在几天内提交？", search=lambda q, k: lexical(q, k=k), generate=generate
    )
    assert result == GroundedAnswer(
        "返程后十个工作日内。", (Chunk("travel.txt", 1, "差旅报销须在返程后十个工作日内提交。"),)
    )


def test_no_evidence_skips_generation() -> None:
    def unexpected(prompt: str) -> str:
        pytest.fail("generate must not be called when there is no evidence")

    assert answer_question("天气如何？", search=lambda q, k: (), generate=unexpected) == (
        GroundedAnswer(None)
    )


def test_model_can_abstain_when_retrieved_context_is_insufficient() -> None:
    result = answer_question(
        "差旅报销金额上限？",
        search=lambda q, k: (Chunk("travel.txt", 1, "十个工作日"),),
        generate=lambda prompt: '{"answer":null,"citations":[]}',
    )
    assert result == GroundedAnswer(None)
