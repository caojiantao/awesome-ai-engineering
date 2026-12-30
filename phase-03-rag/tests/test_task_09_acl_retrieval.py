from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk, retrieve
from ai_engineering_phase_03.task_09_acl_retrieval import (
    Search,
    authorized_search,
    evaluate_acl,
    load_access_cases,
)


def test_acl_filters_before_top_k_and_preserves_only_allowed_chunks() -> None:
    chunks = (
        Chunk("private.txt", 1, "密码重置账号"),
        Chunk("public.txt", 1, "密码重置账号"),
        Chunk("other.txt", 1, "密码重置账号"),
    )
    visible = authorized_search(lambda q, k: retrieve(chunks, q, k=k), frozenset({"public.txt"}))
    assert visible("密码重置", 1) == (chunks[1],)


def test_acl_evaluation_catches_leak_and_expected_source_miss() -> None:
    chunks = (
        Chunk("hr-private.txt", 1, "员工紧急联系人"),
        Chunk("account.txt", 1, "忘了口令可重置密码"),
    )
    cases = load_access_cases(Path(__file__).resolve().parents[1] / "datasets" / "acl_v1.json")

    def search_for(allowed_sources: frozenset[str]) -> Search:
        """每道题按自己的授权名单创建过滤后的检索器。"""

        def search(query: str, k: int) -> tuple[Chunk, ...]:
            return authorized_search(
                lambda inner_query, limit: retrieve(chunks, inner_query, k=limit),
                allowed_sources,
            )(query, k)

        return search

    report = evaluate_acl(cases, search_for)
    assert report["passed"] == 3
    assert report["acl_leaks"] == 0
