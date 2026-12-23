"""任务 02：按并发上限执行批任务，并隔离单项失败。"""

import asyncio
from collections.abc import Awaitable, Callable

from ai_engineering_phase_01.task_01_domain import Batch, ItemResult, ItemStatus

# Callable 描述“可调用对象”；handler 被调用后返回一个 Awaitable[str]。
# 这能让普通函数、对象实现的 __call__ 等形式都作为处理器传入。
ItemHandler = Callable[[str], Awaitable[str]]


class AsyncBatchProcessor:
    """并发执行批次中的工作项，并按输入顺序返回结果。"""

    def __init__(
        self,
        handler: ItemHandler,
        *,
        max_concurrency: int,
        item_timeout: float | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if item_timeout is not None and item_timeout <= 0:
            raise ValueError("item_timeout must be greater than 0")

        self._handler = handler
        # Semaphore 像带容量的闸门：同时最多允许 max_concurrency 个协程进入临界区。
        # 它限制的是正在执行 handler 的数量，不会创建线程或进程。
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._item_timeout = item_timeout

    async def run(self, batch: Batch) -> tuple[ItemResult, ...]:
        """执行所有工作项；单项异常会记为失败，批次取消会向调用方传播。"""

        async def run_item(item_id: str, payload: str) -> ItemResult:
            try:
                # async with 保证正常返回、抛异常或取消时都会释放 Semaphore 名额。
                async with self._semaphore:
                    if self._item_timeout is None:
                        value = await self._handler(payload)
                    else:
                        # asyncio.timeout 在超时后取消当前协程，并将取消转换为 TimeoutError。
                        async with asyncio.timeout(self._item_timeout):
                            value = await self._handler(payload)
                return ItemResult(item_id, ItemStatus.SUCCEEDED, value=value)
            except TimeoutError:
                return ItemResult(
                    item_id,
                    ItemStatus.FAILED,
                    error=f"item timed out after {self._item_timeout} seconds",
                )
            except Exception as exc:
                return ItemResult(
                    item_id,
                    ItemStatus.FAILED,
                    error=f"{type(exc).__name__}: {exc}",
                )

        # create_task 让各项协程并发推进；Semaphore 再限制真正进入 handler 的数量。
        # gather 按传入 task 的顺序返回结果，即使任务完成先后不同，也保持输入顺序。
        tasks = [asyncio.create_task(run_item(item.item_id, item.payload)) for item in batch.items]
        # 不捕获 CancelledError：调用方取消整个批次时，取消会传播给 gather 和子任务。
        return tuple(await asyncio.gather(*tasks))
