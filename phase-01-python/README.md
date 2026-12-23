# Phase 01：Python 工程基础

## 目标

将成熟的 Java 工程经验迁移到 Python，掌握其类型、异步和项目组织方式，独立交付结构清晰、可测试的小型应用。

## 知识与深度

- **掌握：** Python 语法与数据模型、集合、函数、OOP、异常、模块与包。
- **掌握：** 类型注解、Protocol、Generic、Pydantic 数据校验。
- **深入理解：** asyncio 的 event loop、Task、取消、超时、并发限制。
- **掌握：** FastAPI、pytest、日志、调试和 `pyproject.toml`。

## 实践任务

实现一个异步批处理核心库和最小 API：提交批处理任务、限制并发、处理单项超时与取消，并返回逐项结果。不接入 LLM。后台状态查询和流式进度留到确有长任务需求的后续阶段。

文件名与学习任务编号保持一致，方便按顺序阅读实现和测试：

| 学习任务 | 实现文件 | 测试文件 |
| --- | --- | --- |
| 任务 01：需求契约与领域模型 | `task_01_domain.py` | `test_task_01_domain.py` |
| 任务 02：异步执行与并发控制 | `task_02_async_processor.py` | `test_task_02_async_processor.py` |
| 任务 03：Pydantic 与 FastAPI 边界 | `task_03_fastapi_boundary.py` | `test_task_03_fastapi_boundary.py` |

`main.py` 是应用启动入口，不绑定单个学习任务，因此不增加任务编号。

### 任务 01：需求契约与领域模型

本步只定义任务输入、状态和结果，不实现调度器或 HTTP API。

- 输入项包含稳定的 `item_id` 与非空 `payload`。
- 批任务包含稳定的 `batch_id` 与至少一个输入项；同一批次内 `item_id` 不重复。
- 单项状态至少区分 `pending`、`succeeded`、`failed`、`cancelled`。
- 单项结果记录输入 ID、状态，以及成功值或失败信息；不得同时伪造成功值和失败信息。
- 模型使用标准库 dataclass/Enum 与类型注解；外部输入校验后续再放到 Pydantic 边界。

**本步验收：** 项目使用 Python 3.12+ 独立虚拟环境；模型能拒绝空 ID、空 payload、空批次、批次内重复 ID，以及不合法的成功/失败结果组合；测试覆盖有效和无效边界。

### 任务 02：异步执行与并发控制

- 使用 `asyncio` 执行异步 handler，并用 `Semaphore` 限制同时运行的工作项数量。
- 每个工作项独立记录成功或失败，单项异常不影响其他项；结果顺序与输入顺序一致。
- 可配置单项超时；超时记为该项失败。调用方取消整个批次时，取消向上传播并清理子任务。

**本步验收：** 测试证明并发峰值不超过配置值、乱序完成仍按输入排序、单项失败隔离、超时生效、批次取消能清理 worker，且非法并发/超时参数被拒绝。

### 任务 03：Pydantic 与 FastAPI 边界

- 用 Pydantic 定义不可变请求/响应 DTO，并校验非空 ID、payload 和批次。
- 通过应用工厂注入异步 handler，让领域层和批处理器不依赖 FastAPI。
- 提供 `POST /batches/process`，同步等待批次完成并返回逐项结果。
- 使用真实测试 handler 完成 API 集成测试，并检查自动生成的 OpenAPI。

**本步验收：** 合法批次返回成功/失败结果；非法输入返回结构化 422；OpenAPI 包含批处理端点；原有核心测试继续通过。

## 环境与运行

要求 Python 3.12+。本阶段已在 Python 3.14.6 验证。

```bash
cd phase-01-python
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

# 启动 API：http://127.0.0.1:8000/docs
phase01-api
```

请求示例：

```bash
curl -X POST http://127.0.0.1:8000/batches/process \
  -H 'Content-Type: application/json' \
  -d '{"batch_id":"demo","items":[{"item_id":"1","payload":"hello"}]}'
```

## 质量检查

```bash
python -m pytest
ruff check .
ruff format --check .
mypy
```

学习原理、Java 对照与阶段边界见 [学习总结](docs/learning-summary.md)。

## 验收标准

- 干净环境可安装、运行和测试，项目使用独立依赖。
- 对成功、校验失败、超时、取消和部分失败有自动化测试。
- 能解释 Java thread 与 coroutine 的差异，以及 Python 可变对象和类型注解的运行时边界。
- 静态检查和测试通过；当前实现不记录 payload 等敏感内容；并发测试无泄漏。

**交付物：** 源码、测试、API 文档、架构简述、验证输出和学习复盘。详细拆分见 [总路线图](../ROADMAP.md)。
