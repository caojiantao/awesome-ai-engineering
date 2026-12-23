"""本地演示应用入口。"""

import asyncio

import uvicorn

from ai_engineering_phase_01.task_03_fastapi_boundary import create_app


async def uppercase_handler(payload: str) -> str:
    """用真实协程模拟 I/O 处理，并把输入转换为大写。"""

    # sleep(0) 主动把执行权交回 event loop；真实项目中这里通常是异步 I/O。
    await asyncio.sleep(0)
    return payload.upper()


app = create_app(uppercase_handler)


def run() -> None:
    """通过项目命令启动开发服务器。"""

    uvicorn.run("ai_engineering_phase_01.main:app", host="127.0.0.1", port=8000)
