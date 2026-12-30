"""任务 11：统一报告证据检索质量与检索延迟，不调用生成模型。"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk, ingest
from ai_engineering_phase_03.task_02_semantic import LOCAL_MODEL, SemanticIndex, load_local_embedder

Search = Callable[[str, int], tuple[Chunk, ...]]


def percentile(values: list[float], quantile: float) -> float:
    """Nearest-rank 百分位，样本少时结果直观且不插造观测值。"""
    if not values or not 0 < quantile <= 1:
        raise ValueError("percentile requires values and a quantile in (0, 1]")
    ordered = sorted(values)
    return ordered[math.ceil(quantile * len(ordered)) - 1]


def evaluate_retrieval(dataset: Path, search: Search, *, k: int) -> dict[str, object]:
    """按标注的文件和行计算证据召回、MRR 与纯检索 P95。"""
    if k < 1:
        raise ValueError("k must be positive")
    payload = json.loads(dataset.read_text(encoding="utf-8"))
    cases = payload["cases"]
    if not cases:
        raise ValueError("dataset must contain at least one case")

    evidence_recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    rows: list[dict[str, object]] = []
    for case in cases:
        required = {(doc, line) for doc, line in case["required_sources"]}
        if not required:
            # 无答案题没有标注证据，不参与检索召回；拒答能力由 Task 05 评测。
            rows.append({"id": case["id"], "has_required_evidence": False})
            continue
        started = time.perf_counter()
        hits = search(case["question"], k)
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)
        retrieved = [(chunk.document_id, chunk.line) for chunk in hits]
        rank = next((i for i, source in enumerate(retrieved, start=1) if source in required), None)
        evidence_recalls.append(len(required.intersection(retrieved)) / len(required))
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        rows.append(
            {
                "id": case["id"],
                "has_required_evidence": True,
                "first_relevant_rank": rank,
                "retrieved_sources": [[doc, line] for doc, line in retrieved],
                "evidence_recall_at_k": evidence_recalls[-1],
                "latency_ms": latency_ms,
            }
        )
    if not latencies:
        raise ValueError("dataset has no answerable cases")
    return {
        "dataset_version": payload["version"],
        "k": k,
        "answerable_cases": len(latencies),
        "unanswerable_cases_excluded": len(cases) - len(latencies),
        "evidence_recall_at_k": sum(evidence_recalls) / len(evidence_recalls),
        "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "retrieval_p95_ms": percentile(latencies, 0.95),
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="评测证据检索质量与 P95 延迟")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    print("加载本地模型和文档索引…", file=sys.stderr, flush=True)
    embed, embed_query = load_local_embedder()
    index = SemanticIndex.build(ingest(args.corpus), embed, embed_query=embed_query)
    report = evaluate_retrieval(args.dataset, index.search, k=args.k)
    report.update(embedding_model=LOCAL_MODEL, model_calls=0, estimated_cost=0)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
