"""任务 07：对首阶段检索返回的候选片段重新打分。"""

import math
from collections.abc import Callable, Sequence

from ai_engineering_phase_03.task_01_retrieval import Chunk


def rerank(
    query: str,
    candidates: tuple[Chunk, ...],
    *,
    score_pairs: Callable[[list[tuple[str, str]]], Sequence[float]],
    k: int,
) -> tuple[Chunk, ...]:
    """批量为 (问题, 片段原文) 打分，仅返回重排后的前 k 个原始片段。"""
    if k < 1:
        raise ValueError("k must be positive")
    if not candidates:
        return ()

    # 重排器只给候选打分，不生成新的片段，也不改变原文和引用位置。
    scores = score_pairs([(query, chunk.text) for chunk in candidates])
    if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
        raise ValueError("expected one finite score per candidate")
    # 同分时保留首阶段顺序，不让文件名或行号成为新的相关性信号。
    ranked = sorted(zip(scores, candidates, strict=True), key=lambda item: -item[0])
    return tuple(chunk for _, chunk in ranked[:k])
