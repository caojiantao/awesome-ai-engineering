import pytest

from ai_engineering_phase_01.batch import Batch, ItemResult, ItemStatus, WorkItem
from ai_engineering_phase_01.processor import AsyncBatchProcessor


def test_valid_batch_and_success_result() -> None:
    batch = Batch("batch-1", (WorkItem("item-1", "hello"),))
    result = ItemResult("item-1", ItemStatus.SUCCEEDED, value="HELLO")

    assert batch.batch_id == "batch-1"
    assert result.value == "HELLO"


@pytest.mark.parametrize(
    ("item_id", "payload"),
    [("", "payload"), ("   ", "payload"), ("item-1", ""), ("item-1", "  ")],
)
def test_work_item_rejects_empty_fields(item_id: str, payload: str) -> None:
    with pytest.raises(ValueError):
        WorkItem(item_id, payload)


def test_batch_rejects_empty_id_and_empty_items() -> None:
    with pytest.raises(ValueError, match="batch_id"):
        Batch(" ", (WorkItem("item-1", "payload"),))

    with pytest.raises(ValueError, match="at least one"):
        Batch("batch-1", ())


def test_batch_rejects_duplicate_item_ids() -> None:
    with pytest.raises(ValueError, match="unique"):
        Batch("batch-1", (WorkItem("same", "one"), WorkItem("same", "two")))


def test_failed_result_requires_only_error() -> None:
    assert ItemResult("item-1", ItemStatus.FAILED, error="timeout").error == "timeout"

    with pytest.raises(ValueError, match="requires error"):
        ItemResult("item-1", ItemStatus.FAILED)

    with pytest.raises(ValueError, match="forbids value"):
        ItemResult("item-1", ItemStatus.FAILED, value="unexpected", error="timeout")


@pytest.mark.parametrize("status", [ItemStatus.PENDING, ItemStatus.CANCELLED])
def test_pending_and_cancelled_results_carry_no_outcome(status: ItemStatus) -> None:
    assert ItemResult("item-1", status).status is status

    with pytest.raises(ValueError, match="cannot carry"):
        ItemResult("item-1", status, value="unexpected")


def test_success_result_requires_value_and_forbids_error() -> None:
    with pytest.raises(ValueError, match="requires value"):
        ItemResult("item-1", ItemStatus.SUCCEEDED)

    with pytest.raises(ValueError, match="forbids error"):
        ItemResult("item-1", ItemStatus.SUCCEEDED, value="done", error="unexpected")


def test_processor_limits_concurrency_and_preserves_input_order() -> None:
    import asyncio

    async def scenario() -> tuple[ItemResult, ...]:
        active = 0
        peak_active = 0

        async def handler(payload: str) -> str:
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            await asyncio.sleep(0.01 if payload == "slow" else 0.001)
            active -= 1
            return payload.upper()

        batch = Batch(
            "batch-1",
            (WorkItem("first", "slow"), WorkItem("second", "fast"), WorkItem("third", "fast")),
        )
        results = await AsyncBatchProcessor(handler, max_concurrency=2).run(batch)

        # 慢任务故意排在第一项；后续快任务先完成，但 gather 仍按输入顺序交付。
        assert peak_active == 2
        return results

    results = asyncio.run(scenario())
    assert [result.item_id for result in results] == ["first", "second", "third"]
    assert [result.value for result in results] == ["SLOW", "FAST", "FAST"]


def test_processor_isolates_item_failure() -> None:
    import asyncio

    async def handler(payload: str) -> str:
        if payload == "bad":
            raise RuntimeError("handler failed")
        return payload.upper()

    batch = Batch("batch-1", (WorkItem("bad-item", "bad"), WorkItem("ok-item", "ok")))
    results = asyncio.run(AsyncBatchProcessor(handler, max_concurrency=2).run(batch))

    assert results[0].status is ItemStatus.FAILED
    assert results[0].error == "RuntimeError: handler failed"
    assert results[1].status is ItemStatus.SUCCEEDED


def test_processor_marks_timed_out_items_as_failed() -> None:
    import asyncio

    async def handler(payload: str) -> str:
        await asyncio.sleep(0.05)
        return payload

    batch = Batch("batch-1", (WorkItem("slow-item", "slow"),))
    results = asyncio.run(
        AsyncBatchProcessor(handler, max_concurrency=1, item_timeout=0.001).run(batch)
    )

    assert results[0].status is ItemStatus.FAILED
    assert "timed out" in (results[0].error or "")


def test_cancelling_batch_propagates_and_cleans_up_workers() -> None:
    import asyncio

    async def scenario() -> None:
        started = asyncio.Event()
        cleaned_up = asyncio.Event()

        async def handler(payload: str) -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned_up.set()
            # Event 永远不会主动置位；该行只用于向静态类型检查器补全返回路径。
            raise AssertionError("unreachable")

        batch = Batch("batch-1", (WorkItem("item-1", "payload"),))
        task = asyncio.create_task(AsyncBatchProcessor(handler, max_concurrency=1).run(batch))
        await started.wait()
        task.cancel()

        # asyncio.CancelledError 是 BaseException 的子类，不应被普通失败处理吞掉。
        with pytest.raises(asyncio.CancelledError):
            await task
        # handler 的 finally 被执行，说明取消确实传入正在运行的协程。
        assert cleaned_up.is_set()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("max_concurrency", "item_timeout"),
    [(0, None), (1, 0), (1, -1)],
)
def test_processor_rejects_invalid_limits(max_concurrency: int, item_timeout: float | None) -> None:
    async def handler(payload: str) -> str:
        return payload

    with pytest.raises(ValueError):
        AsyncBatchProcessor(handler, max_concurrency=max_concurrency, item_timeout=item_timeout)
