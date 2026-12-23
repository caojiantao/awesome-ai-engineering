# Phase 01 学习总结

## 已掌握的核心机制

### Python 数据模型

- 使用 `dataclass(frozen=True, slots=True)` 表达不可变领域对象。
- 使用 `StrEnum` 表达有限状态，而不是散落字符串。
- 在 `__post_init__` 中维护领域不变量；类型注解本身不会在运行时校验数据。
- 使用 tuple 表达不可变集合，避免批次创建后被调用方修改。

### asyncio

- coroutine 是可暂停的计算，不等同于 Java thread；多个 coroutine 通常在一个 event loop 线程中协作推进。
- `await` 只在协程主动让出执行权时允许其他任务推进，因此阻塞 I/O 仍会阻塞 event loop。
- `create_task` 负责调度 coroutine，`Semaphore` 约束进入 handler 的并发数，`gather` 聚合并按输入顺序返回结果。
- 超时本质上通过取消实现；`CancelledError` 不应被普通业务异常处理吞掉。
- `async with` 能在成功、异常和取消路径上可靠释放并发名额。

### Web 与数据边界

- Pydantic DTO 负责不可信外部输入的格式校验，dataclass 领域对象负责核心业务不变量。
- `model_validator` 适合需要观察多个字段或列表元素的规则，例如批次内 ID 唯一。
- FastAPI 根据类型模型生成 OpenAPI，并把请求校验失败映射为结构化 422。
- 应用工厂注入 handler，使 HTTP 层、批处理核心和具体业务行为可以独立测试和替换。

### 工程实践

- 项目使用独立 `.venv`、`pyproject.toml` 和 `src` layout。
- pytest 覆盖模型边界、并发、超时、取消、失败隔离和 API 集成。
- Ruff 负责格式与常见代码问题，mypy strict 负责静态类型检查。
- 测试使用真实异步 handler；ASGI 集成测试不需要启动网络端口。

## Java 对照与关键差异

| Java 经验 | Python 对应与差异 |
| --- | --- |
| POJO / record | dataclass；类型注解默认不做运行时校验 |
| enum | Enum / StrEnum；可直接与 JSON 字符串衔接 |
| Thread / Executor | coroutine / event loop；I/O 并发通常不需要一任务一线程 |
| Semaphore | 语义相近，但 `asyncio.Semaphore` 等待时让出 event loop |
| CompletableFuture.allOf | `asyncio.gather`，直接返回与输入顺序对应的结果 |
| Bean Validation | Pydantic，在解析请求时生成校验后的模型 |
| Spring Controller + DI | FastAPI route + 应用工厂/依赖注入；本练习选择显式工厂注入 |

## 已知边界

- API 会等待整个批次完成，不提供后台任务、状态存储或流式进度。
- handler 是教学用大写转换，不代表生产业务。
- 状态只存在于单次请求内，没有数据库或跨进程恢复。
- 这些能力属于后续 Agent 长任务与 Durable Execution 范畴，不在本阶段提前实现。

## 验收结论

Phase 01 已形成从领域模型、异步核心、API 边界到自动化质量检查的完整最小闭环，可以进入 Phase 02。后续学习仍需持续使用这些能力，而不是把 Python 工程基础视为一次性知识。
