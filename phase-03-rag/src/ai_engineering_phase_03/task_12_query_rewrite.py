"""任务 12：对比原问题与规则扩展后的多查询检索。"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk, ingest
from ai_engineering_phase_03.task_02_semantic import LOCAL_MODEL, SemanticIndex, load_local_embedder
from ai_engineering_phase_03.task_11_retrieval_evaluation import evaluate_retrieval

Rewriter = Callable[[str], tuple[str, ...]]
Search = Callable[[str, int], tuple[Chunk, ...]]


def rule_rewrite(query: str) -> tuple[str, ...]:
    """仅用可审阅的术语别名演示改写；生产别名需基于领域验证维护。"""
    aliases = {
        "口令": "密码",
        "外来人员": "访客",
        "短期出入凭证": "临时通行证",
        "公司的出入证": "员工门禁卡",
        "弄丢": "遗失",
    }
    rewritten = query
    for source, target in aliases.items():
        rewritten = rewritten.replace(source, target)
    return (query, rewritten) if rewritten != query else (query,)


def multi_query_search(
    query: str,
    k: int,
    *,
    search: Search,
    rewrite: Rewriter,
) -> tuple[Chunk, ...]:
    """检索原问题和改写问题，按各次排名做 RRF；相同片段只计每路首个名次。"""
    variants = tuple(dict.fromkeys(rewrite(query)))
    if not variants or variants[0] != query:
        raise ValueError("rewriter must return the original query first")
    rankings = [search(variant, k) for variant in variants]
    scores: dict[Chunk, float] = {}
    for ranking in rankings:
        seen: set[Chunk] = set()
        for rank, chunk in enumerate(ranking, start=1):
            if chunk not in seen:
                scores[chunk] = scores.get(chunk, 0.0) + 1 / (60 + rank)
                seen.add(chunk)
    return tuple(
        sorted(scores, key=lambda chunk: (-scores[chunk], chunk.document_id, chunk.line))[:k]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="评估查询改写对检索证据的影响")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    print("加载本地模型和文档索引…", file=sys.stderr, flush=True)
    embed, embed_query = load_local_embedder()
    index = SemanticIndex.build(ingest(args.corpus), embed, embed_query=embed_query)
    baseline = evaluate_retrieval(args.dataset, index.search, k=args.k)

    def rewritten_search(query: str, k: int) -> tuple[Chunk, ...]:
        return multi_query_search(query, k, search=index.search, rewrite=rule_rewrite)

    rewritten = evaluate_retrieval(args.dataset, rewritten_search, k=args.k)
    print(
        json.dumps(
            {"embedding_model": LOCAL_MODEL, "baseline": baseline, "rule_rewrite_rrf": rewritten},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
