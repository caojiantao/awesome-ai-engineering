"""任务 06：用倒数排名融合对比词法、语义与混合检索。"""

import argparse
import json
import sys
from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk, evaluate, ingest, retrieve
from ai_engineering_phase_03.task_02_semantic import LOCAL_MODEL, SemanticIndex, load_local_embedder


def fuse_rankings(
    *rankings: tuple[Chunk, ...], k: int, rank_constant: int = 60
) -> tuple[Chunk, ...]:
    """按 RRF 合并候选：每路第 r 名贡献 1 / (rank_constant + r)。"""
    if k < 1 or rank_constant < 1:
        raise ValueError("k and rank_constant must be positive")
    scores: dict[Chunk, float] = {}
    for ranking in rankings:
        # 只融合名次，不直接相加量纲不同的字面匹配分与余弦分。
        for rank, chunk in enumerate(dict.fromkeys(ranking), start=1):
            scores[chunk] = scores.get(chunk, 0.0) + 1 / (rank_constant + rank)
    # 按片段去重而不是按文件去重，避免丢失同文件内的不同证据行。
    return tuple(sorted(scores, key=lambda c: (-scores[c], c.document_id, c.line, c.text))[:k])


def main() -> None:
    parser = argparse.ArgumentParser(description="对照词法、语义和混合检索")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.k <= args.candidate_k:
        parser.error("需要满足 1 <= --k <= --candidate-k")

    chunks = ingest(args.corpus)
    print("加载本地向量模型并构建文档索引…", file=sys.stderr, flush=True)
    embed, embed_query = load_local_embedder()
    index = SemanticIndex.build(chunks, embed, embed_query=embed_query)
    candidates: dict[str, tuple[Chunk, ...]] = {}

    def semantic(query: str, k: int) -> tuple[Chunk, ...]:
        # 语义基线与融合共享同一批候选，避免重复编码同一个问题。
        if query not in candidates:
            candidates[query] = index.search(query, args.candidate_k)
        return candidates[query][:k]

    def hybrid(query: str, k: int) -> tuple[Chunk, ...]:
        return fuse_rankings(
            retrieve(chunks, query, k=args.candidate_k), semantic(query, args.candidate_k), k=k
        )

    report = {
        "embedding_model": LOCAL_MODEL,
        "candidate_k": args.candidate_k,
        "lexical": evaluate(chunks, args.dataset, k=args.k),
        "semantic": evaluate(chunks, args.dataset, k=args.k, search=semantic),
        "hybrid": evaluate(chunks, args.dataset, k=args.k, search=hybrid),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
