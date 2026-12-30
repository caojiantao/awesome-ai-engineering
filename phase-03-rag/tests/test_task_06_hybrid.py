import pytest

from ai_engineering_phase_03.task_01_retrieval import Chunk
from ai_engineering_phase_03.task_06_hybrid import fuse_rankings


def test_shared_chunk_moves_up_without_collapsing_source_lines() -> None:
    a = Chunk("account.txt", 1, "重置密码")
    b = Chunk("account.txt", 2, "链接有效期")
    c = Chunk("travel.txt", 1, "报销时限")
    assert fuse_rankings((a, b), (c, b), k=3) == (b, a, c)


def test_empty_branch_preserves_semantic_order() -> None:
    a = Chunk("a.txt", 1, "a")
    b = Chunk("b.txt", 1, "b")
    assert fuse_rankings((), (b, a), k=1) == (b,)
    assert fuse_rankings((), (), k=1) == ()
    with pytest.raises(ValueError, match="positive"):
        fuse_rankings((a,), k=0)
