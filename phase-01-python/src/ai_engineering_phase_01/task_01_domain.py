"""任务 01：异步批处理器的领域类型。"""

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class WorkItem:
    """批次中的一个输入项。"""

    item_id: str
    payload: str

    def __post_init__(self) -> None:
        if not self.item_id.strip():
            raise ValueError("item_id must not be empty")
        if not self.payload.strip():
            raise ValueError("payload must not be empty")


@dataclass(frozen=True, slots=True)
class Batch:
    """由唯一标识的工作项组成的非空批次。"""

    batch_id: str
    items: tuple[WorkItem, ...]

    def __post_init__(self) -> None:
        if not self.batch_id.strip():
            raise ValueError("batch_id must not be empty")
        if not self.items:
            raise ValueError("batch must contain at least one item")

        # item_id 是结果关联输入的唯一依据，领域层必须阻止同一批次出现歧义。
        item_ids = [item.item_id for item in self.items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("item_id values must be unique within a batch")


class ItemStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class ItemResult:
    """单个工作项的结果；成功携带结果值，失败携带错误原因。"""

    item_id: str
    status: ItemStatus
    value: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.item_id.strip():
            raise ValueError("item_id must not be empty")

        # 状态和值组成一个整体不变量，避免出现“既成功又有错误”等非法中间状态。
        if self.status is ItemStatus.SUCCEEDED:
            if self.value is None or self.error is not None:
                raise ValueError("succeeded result requires value and forbids error")
        elif self.status is ItemStatus.FAILED:
            if self.error is None or self.value is not None:
                raise ValueError("failed result requires error and forbids value")
        elif self.value is not None or self.error is not None:
            raise ValueError("pending or cancelled result cannot carry value or error")
