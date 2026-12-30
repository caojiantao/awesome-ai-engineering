"""任务 15：以同一份原文证据对照两种切片策略。"""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_02_semantic import (
    LOCAL_MODEL,
    Embed,
    SemanticIndex,
    load_local_embedder,
)
from ai_engineering_phase_03.task_13_ingestion import TextChunk, chunk_text
from ai_engineering_phase_03.task_14_recursive_chunking import recursive_chunk_text


def first_evidence_rank(
    hits: tuple[TextChunk, ...], source: str, start: int, end: int
) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        # 只命中同文件或部分重叠不算：本任务要求单个片段包含完整证据。
        if hit.source == source and hit.start_char <= start < end <= (
            hit.start_char + len(hit.text)
        ):
            return rank
    return None


def compare(
    documents: dict[str, str],
    cases: list[dict[str, str]],
    embed: Embed,
    embed_query: Embed,
    *,
    max_chars: int,
    overlap_chars: int,
    k: int,
) -> dict[str, object]:
    if not cases or k < 1:
        raise ValueError("require at least one case and positive k")
    evidence_spans = []
    for case in cases:
        text = documents[case["source"]]
        evidence = case["evidence"]
        start = text.find(evidence)
        # 两种切片共享同一个原文字符范围；证据标注重复时不能任取第一处。
        if not evidence or start < 0 or text.find(evidence, start + 1) != -1:
            raise ValueError(f"{case['id']}: evidence must appear exactly once in its source")
        evidence_spans.append((start, start + len(evidence)))

    report: dict[str, object] = {"k": k, "max_chars": max_chars, "overlap_chars": overlap_chars}
    for name, split in (("window", chunk_text), ("recursive", recursive_chunk_text)):
        chunks = tuple(
            chunk
            for source, text in sorted(documents.items())
            for chunk in split(source, text, max_chars=max_chars, overlap_chars=overlap_chars)
        )
        # 复用现有排序器；line 仅作为内部编号，评测始终回到 TextChunk 的真实偏移。
        index_chunks = tuple(
            Chunk(chunk.source, i, chunk.text) for i, chunk in enumerate(chunks, 1)
        )
        index = SemanticIndex.build(index_chunks, embed, embed_query=embed_query)
        rows = []
        ranks = []
        for case, (start, end) in zip(cases, evidence_spans, strict=True):
            hits = tuple(chunks[hit.line - 1] for hit in index.search(case["question"], k))
            rank = first_evidence_rank(hits, case["source"], start, end)
            ranks.append(rank)
            # 区分证据被切散和证据存在但没有排进 Top K。
            rows.append(
                {
                    "id": case["id"],
                    "evidence_in_index": first_evidence_rank(chunks, case["source"], start, end)
                    is not None,
                    "first_evidence_rank": rank,
                }
            )
        report[name] = {
            "chunk_count": len(chunks),
            "indexed_chars": sum(len(chunk.text) for chunk in chunks),
            "recall_at_k": mean(rank is not None for rank in ranks),
            "mrr_at_k": mean(1 / rank if rank is not None else 0 for rank in ranks),
            "cases": rows,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="对照两种字符切片的完整证据召回")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--max-chars", type=int, default=50)
    parser.add_argument("--overlap-chars", type=int, default=8)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    documents = {path.name: path.read_text(encoding="utf-8") for path in args.corpus.glob("*.txt")}
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    print(f"加载 {LOCAL_MODEL}，随后为两种切片分别建索引…", file=sys.stderr, flush=True)
    embed, embed_query = load_local_embedder()
    report = compare(
        documents,
        cases,
        embed,
        embed_query,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        k=args.k,
    )
    print(json.dumps({"embedding_model": LOCAL_MODEL, **report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
