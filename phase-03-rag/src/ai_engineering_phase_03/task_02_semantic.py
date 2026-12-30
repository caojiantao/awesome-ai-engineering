"""任务 02：同一数据集上的词法与语义检索对照。"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from ai_engineering_phase_03.task_01_retrieval import Chunk, evaluate, ingest

LOCAL_MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

Vector = Sequence[float]
Embed = Callable[[list[str]], Sequence[Vector]]


def _unit(vector: Vector) -> tuple[float, ...]:
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("embedding must have a finite, non-zero norm")
    return tuple(value / norm for value in vector)


@dataclass(frozen=True, slots=True)
class SemanticIndex:
    """保存 chunk 与单位向量；查询时做精确线性扫描，不依赖向量数据库。"""

    chunks: tuple[Chunk, ...]
    vectors: tuple[tuple[float, ...], ...]
    embed: Embed

    @classmethod
    def build(
        cls, chunks: tuple[Chunk, ...], embed: Embed, *, embed_query: Embed | None = None
    ) -> "SemanticIndex":
        if not chunks:
            raise ValueError("corpus must contain at least one chunk")
        # 批量向量化文档一次；评测的后续查询不重复请求文档向量。
        vectors = tuple(_unit(vector) for vector in embed([chunk.text for chunk in chunks]))
        if len(vectors) != len(chunks) or len({len(vector) for vector in vectors}) != 1:
            raise ValueError("embedding count or dimensions do not match the corpus")
        return cls(chunks, vectors, embed if embed_query is None else embed_query)

    def search(self, query: str, k: int) -> tuple[Chunk, ...]:
        if k < 1:
            raise ValueError("k must be positive")
        vectors = self.embed([query])
        if len(vectors) != 1 or len(vectors[0]) != len(self.vectors[0]):
            raise ValueError("query embedding does not match the index dimensions")
        unit_query = _unit(vectors[0])
        # 单位向量的点积就是余弦相似度；不将分数冒充置信度或设置通用阈值。
        ranked = sorted(
            zip(self.chunks, self.vectors, strict=True),
            key=lambda entry: (
                -math.fsum(a * b for a, b in zip(unit_query, entry[1], strict=True)),
                entry[0].document_id,
                entry[0].line,
            ),
        )
        return tuple(chunk for chunk, _ in ranked[:k])


def load_local_embedder() -> tuple[Embed, Embed]:
    """加载本地 BGE，返回分别用于文档和查询的编码函数。"""
    # 延迟加载可选依赖，词法基线和注入手工向量的测试不需要安装模型运行时。
    runtime = import_module("sentence_transformers")
    # 离线时直接查本地文件，避免先尝试访问 Hub 再输出回退警告。
    hub_constants = import_module("huggingface_hub.constants")
    model = runtime.SentenceTransformer(
        LOCAL_MODEL, device="cpu", local_files_only=hub_constants.HF_HUB_OFFLINE
    )

    def encode(texts: list[str]) -> list[list[float]]:
        return [[float(value) for value in row] for row in model.encode(texts)]

    def encode_queries(texts: list[str]) -> list[list[float]]:
        # 短查询加检索指令，文档原文保持不变。
        return encode([f"{QUERY_PREFIX}{text}" for text in texts])

    return encode, encode_queries


def main() -> None:
    parser = argparse.ArgumentParser(description="对照词法与真实 Embedding 检索")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--quiet", action="store_true", help="关闭进度提示")
    args = parser.parse_args()
    started = time.monotonic()

    def progress(message: str) -> None:
        # 立即刷新 stderr，避免下载或编码等待时无提示，也不污染 stdout 的 JSON。
        if not args.quiet:
            print(f"[+{time.monotonic() - started:.2f}s] {message}", file=sys.stderr, flush=True)

    progress("读取语料并运行词法基线…")
    chunks = ingest(args.corpus)
    lexical = evaluate(chunks, args.dataset, k=args.k)
    progress(f"加载 {LOCAL_MODEL}（首次运行可能下载模型权重）…")
    try:
        embed, embed_query = load_local_embedder()
    except ModuleNotFoundError as exc:
        if exc.name != "sentence_transformers":
            raise
        parser.exit(1, "请先安装本地推理依赖：python -m pip install -e '.[local]'\n")
    progress(f"模型已就绪，批量向量化 {len(chunks)} 个文档片段…")
    index = SemanticIndex.build(chunks, embed, embed_query=embed_query)
    progress("文档索引已就绪，开始逐题检索。")
    query_number = 0

    def search_with_progress(query: str, k: int) -> tuple[Chunk, ...]:
        nonlocal query_number
        query_number += 1
        progress(f"第 {query_number} 题：查询向量化与排序…")
        hits = index.search(query, k)
        progress(f"第 {query_number} 题：检索完成，返回 {len(hits)} 个片段。")
        return hits

    semantic = evaluate(chunks, args.dataset, k=args.k, search=search_with_progress)
    progress("评测完成，输出对比报告。")
    print(
        json.dumps(
            {"embedding_model": LOCAL_MODEL, "lexical": lexical, "semantic": semantic}, indent=2
        )
    )


if __name__ == "__main__":
    main()
