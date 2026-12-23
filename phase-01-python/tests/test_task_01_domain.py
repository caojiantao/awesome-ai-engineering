import pytest

from ai_engineering_phase_01.task_01_domain import Batch, ItemResult, ItemStatus, WorkItem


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
