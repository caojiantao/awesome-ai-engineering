"""任务 01：不依赖模型的切片、词法检索与离线评测基线。"""

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Chunk:
    document_id: str
    line: int
    text: str


def ingest(corpus: Path) -> tuple[Chunk, ...]:
    """读取 UTF-8 文本；重建内存快照，不保留已删除或更新前的内容。"""
    # 保留原始行号，过滤空行后仍能直接定位证据。
    return tuple(
        Chunk(path.name, line, text.strip())
        for path in sorted(corpus.glob("*.txt"))
        for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if text.strip()
    )


def _terms(text: str) -> set[str]:
    # 中文用相邻字对，避免依赖分词模型；它只衡量字面重合，不做语义匹配。
    terms = set(re.findall(r"[a-z0-9]+", text.lower()))
    for span in re.findall(r"[\u4e00-\u9fff]+", text):
        terms.update(span[i : i + 2] for i in range(len(span) - 1))
    return terms


def retrieve(chunks: tuple[Chunk, ...], query: str, *, k: int) -> tuple[Chunk, ...]:
    """返回正分候选；分数相同时按来源排序，保证评测可复现。"""
    if k < 1:
        raise ValueError("k must be positive")
    query_terms = _terms(query)
    scored = [(len(query_terms & _terms(chunk.text)), chunk) for chunk in chunks]
    scored.sort(key=lambda pair: (-pair[0], pair[1].document_id, pair[1].line))
    return tuple(chunk for score, chunk in scored if score > 0)[:k]


def evaluate(
    chunks: tuple[Chunk, ...],
    dataset: Path,
    *,
    k: int,
    search: Callable[[str, int], tuple[Chunk, ...]] | None = None,
) -> dict[str, object]:
    """按文档计算 Recall@K 和截断 MRR，保留逐题排名以便复盘。"""
    cases = json.loads(dataset.read_text(encoding="utf-8"))["cases"]
    if not cases:
        raise ValueError("dataset must contain at least one case")
    known = {chunk.document_id for chunk in chunks}
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    details: list[dict[str, object]] = []
    for case in cases:
        relevant = set(case["relevant_documents"])
        if not relevant or not relevant <= known:
            raise ValueError(f"invalid relevant documents for {case['id']}")
        # K 按 chunk 截断；同一文档的多个命中不重复增加召回率。
        query = case["query"]
        hits = retrieve(chunks, query, k=k) if search is None else search(query, k)
        docs = [hit.document_id for hit in hits]
        rank = next((i for i, doc in enumerate(docs, start=1) if doc in relevant), None)
        recalls.append(len(relevant.intersection(docs)) / len(relevant))
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        details.append({"id": case["id"], "first_relevant_rank": rank, "retrieved_documents": docs})
    return {
        "k": k,
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "cases": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="运行离线 RAG 检索基线")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(evaluate(ingest(args.corpus), args.dataset, k=args.k), indent=2))


if __name__ == "__main__":
    main()
