"""任务 03：异步批处理器的 FastAPI 接口层。"""

from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_engineering_phase_01.task_01_domain import Batch, ItemStatus, WorkItem
from ai_engineering_phase_01.task_02_async_processor import AsyncBatchProcessor, ItemHandler


class WorkItemRequest(BaseModel):
    """外部请求中的工作项；Pydantic 负责格式与长度校验。"""

    # frozen 避免校验完成后被意外修改，效果类似 Java 中的不可变 DTO。
    model_config = ConfigDict(frozen=True)

    item_id: Annotated[str, Field(min_length=1, pattern=r".*\S.*")]
    payload: Annotated[str, Field(min_length=1, pattern=r".*\S.*")]


class BatchRequest(BaseModel):
    """批处理请求。重复 ID 属于跨字段规则，需要单独转换到领域模型时校验。"""

    model_config = ConfigDict(frozen=True)

    batch_id: Annotated[str, Field(min_length=1, pattern=r".*\S.*")]
    items: Annotated[list[WorkItemRequest], Field(min_length=1)]

    @model_validator(mode="after")
    def item_ids_must_be_unique(self) -> "BatchRequest":
        """检查需要同时观察多个工作项的批次级约束。"""

        item_ids = [item.item_id for item in self.items]
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("item_id values must be unique within a batch")
        return self


class ItemResultResponse(BaseModel):
    """单项处理结果的 API 表示。"""

    item_id: str
    status: ItemStatus
    value: str | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    """完整批次响应。"""

    batch_id: str
    results: list[ItemResultResponse]


def create_app(
    handler: ItemHandler,
    *,
    max_concurrency: int = 4,
    item_timeout: float | None = 10.0,
) -> FastAPI:
    """创建应用并注入实际处理函数，保持路由与业务处理逻辑解耦。"""

    processor = AsyncBatchProcessor(
        handler,
        max_concurrency=max_concurrency,
        item_timeout=item_timeout,
    )
    app = FastAPI(title="Phase 01 Async Batch API", version="0.1.0")

    @app.post("/batches/process", response_model=BatchResponse)
    async def process_batch(request: BatchRequest) -> BatchResponse:
        # API DTO 只处理外部协议；进入核心逻辑前显式转换为领域对象。
        batch = Batch(
            batch_id=request.batch_id,
            items=tuple(
                WorkItem(item_id=item.item_id, payload=item.payload) for item in request.items
            ),
        )
        # 路由只负责 DTO 与领域对象转换；并发、超时和失败隔离仍由核心处理器负责。
        results = await processor.run(batch)
        return BatchResponse(
            batch_id=batch.batch_id,
            results=[
                ItemResultResponse(
                    item_id=result.item_id,
                    status=result.status,
                    value=result.value,
                    error=result.error,
                )
                for result in results
            ],
        )

    return app
