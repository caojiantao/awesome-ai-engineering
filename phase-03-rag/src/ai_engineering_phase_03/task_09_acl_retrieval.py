"""任务 09：在词法或语义检索时按请求允许的 source 做访问过滤。"""

from collections.abc import Callable
from pathlib import Path
from typing import cast

from ai_engineering_phase_03.task_01_retrieval import Chunk

Search = Callable[[str, int], tuple[Chunk, ...]]


def authorized_search(base_search: Search, allowed_sources: frozenset[str]) -> Search:
    """返回受限检索函数；过滤在 Top K 之前执行，调用方不得传用户自报权限。"""

    def search(query: str, k: int) -> tuple[Chunk, ...]:
        if k < 1:
            raise ValueError("k must be positive")
        # 先取完整排序再过滤，确保低排名的授权片段仍可补足 K 个名额。
        # 教学 Search 契约返回完整排序；生产后端应将 ACL 下推到数据库查询。
        candidates = base_search(query, 2**31 - 1)
        visible = tuple(chunk for chunk in candidates if chunk.document_id in allowed_sources)
        return visible[:k]

    return search


def load_access_cases(path: Path) -> tuple[dict[str, object], ...]:
    """加载显式授权用例，拒绝缺字段和空授权集合。"""
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("ACL dataset must contain a cases list")
    cases = payload["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("ACL dataset requires non-empty cases")
    required = {"id", "query", "allowed_sources", "expected_sources", "forbidden_sources"}
    for case in cases:
        if not isinstance(case, dict) or set(case) != required:
            raise ValueError("ACL case fields do not match the schema")
        if not all(
            isinstance(case[field], list)
            for field in ("allowed_sources", "expected_sources", "forbidden_sources")
        ):
            raise ValueError(f"case {case['id']} source labels must be lists")
        if not case["allowed_sources"]:
            raise ValueError(f"case {case['id']} must declare allowed sources")
        if not all(
            isinstance(source, str)
            for field in ("allowed_sources", "expected_sources", "forbidden_sources")
            for source in case[field]
        ):
            raise ValueError(f"case {case['id']} source labels must be strings")
        if not set(case["expected_sources"]) <= set(case["allowed_sources"]):
            raise ValueError(f"case {case['id']} expects a source outside its ACL")
        if set(case["forbidden_sources"]) & set(case["allowed_sources"]):
            raise ValueError(f"case {case['id']} has contradictory ACL labels")
    return tuple(cast(dict[str, object], case) for case in cases)


def evaluate_acl(
    cases: tuple[dict[str, object], ...], search_for: Callable[[frozenset[str]], Search]
) -> dict[str, object]:
    """同时统计授权召回和禁止来源泄漏；身份与 ACL 由可信调用方提供。"""
    rows: list[dict[str, object]] = []
    for case in cases:
        allowed = frozenset(cast(list[str], case["allowed_sources"]))
        results = search_for(allowed)(cast(str, case["query"]), 10)
        returned = {chunk.document_id for chunk in results}
        expected = set(cast(list[str], case["expected_sources"]))
        forbidden = set(cast(list[str], case["forbidden_sources"]))
        leaked = returned & forbidden
        rows.append(
            {
                "id": case["id"],
                "authorized_recall": len(returned & expected) / len(expected) if expected else 1.0,
                "forbidden_returned": sorted(leaked),
                "pass": not leaked and expected <= returned,
            }
        )
    return {
        "total": len(rows),
        "passed": sum(bool(row["pass"]) for row in rows),
        "acl_leaks": sum(bool(row["forbidden_returned"]) for row in rows),
        "cases": rows,
    }
