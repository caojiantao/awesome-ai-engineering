# Phase 02 学习总结

## 已掌握的核心机制

### Responses API 与客户端分层

- OpenAI-compatible API 是 HTTP 协议边界，不等同于某个 SDK；请求通常包含 model、input 和生成参数。
- `ResponsesTransport` 统一处理认证、base URL、连接池、HTTP 错误与重试，具体能力客户端只构造和解释业务协议。
- HTTP 200 仅表示传输成功，不代表响应结构满足业务契约；缺少文本、usage 或必要字段时仍应显式失败。
- 原始供应商 JSON 被转换为 `TextResponse`、`StructuredResponse` 等稳定领域模型，避免业务层依赖大量易变字段。
- `AsyncClient` 应在多个请求间复用，并通过 `async with` 或 `aclose` 释放连接池。

### Streaming 与 SSE

- Streaming 响应不是一次性 JSON，而是由空行分隔的 Server-Sent Events（SSE）事件流。
- 同一个 SSE 事件可能包含多个 `data:` 行；客户端要先合并事件数据，再进行 JSON 解析。
- `response.output_text.delta` 代表文本增量，`response.completed` 才是协议层完整结束标志。
- HTTP 连接正常关闭不代表生成完整；没有收到 completed 就应把已产生的文本视为不完整结果。
- 流已经向调用方交付部分内容后，不宜自动重放请求，否则可能产生重复文本、重复副作用和额外费用。

### Structured Output

- Pydantic model 可以生成 JSON Schema，服务端的 strict schema 用于约束模型输出格式。
- 服务端校验不是最终信任边界；客户端仍需使用 Pydantic 再次验证类型、范围、额外字段和业务规则。
- 正常完成、明确 refusal、输出 incomplete、HTTP 错误与本地校验失败具有不同语义，应使用不同异常表达。
- 泛型 `StructuredResponse[T]` 让业务代码直接获得确定类型，而不是在各处操作 `dict[str, Any]`。

### Function Calling

Function Calling 的核心循环是：

```text
用户输入
→ 模型返回 function_call
→ 应用校验工具名称和参数
→ 应用执行本地工具
→ 使用同一 call_id 回传 function_call_output
→ 模型继续调用工具或生成最终文本
```

- 模型只提出调用建议，应用始终掌握真正的执行权。
- 工具注册表是能力 allowlist；未知工具必须默认拒绝，不能让模型动态扩大权限。
- 模型参数是不可信输入，即使声明了 strict schema，执行前仍要再次校验。
- 原始 `function_call` 和对应的 `function_call_output` 都要进入下一轮上下文，`call_id` 用于关联调用与结果。
- 工具循环必须限制调用次数、单工具 timeout 和全任务 deadline，防止失控循环或资源长期占用。

### 可靠性与执行预算

- 只对明确的临时错误进行有限重试，例如 429 和 503；参数错误或认证失败通常不应重试。
- 服务端提供 Retry-After 时优先遵守，否则使用带 jitter 的指数退避，避免多个客户端同时重试形成惊群。
- 最大重试次数、最大等待时间、工具调用次数和任务 deadline 都必须是显式预算。
- timeout 通常通过取消协程实现，因此资源清理和 `CancelledError` 传播仍是异步代码的重要边界。
- 自动重试是否安全取决于操作是否幂等；本阶段只为普通非流式生成请求实现有限重试。

### Prompt、Token、延迟与成本

- Prompt 需要稳定名称和版本，Evaluation 报告才能追溯到具体实验条件。
- 模板变量应严格匹配，缺失变量和无效变量都应在调用模型前失败。
- temperature、top_p、max output tokens 等参数会改变质量、稳定性、延迟和成本，必须随评估结果一起记录。
- 延迟测量使用单调时钟 `perf_counter`，避免系统时间校准影响耗时统计。
- 输入和输出 token 价格通常不同，应分别计价；金额计算使用 `Decimal` 避免二进制浮点误差。
- 本地成本只是依据 usage 和外部价格配置的估算，不能冒充供应商最终账单。

### Evaluation

- Golden dataset 需要名称、版本、稳定 case ID、输入和期望结果。
- Exact Match 是规则透明的 baseline；复杂任务再逐步引入 F1、语义评分、LLM-as-a-Judge 和人工抽检。
- 请求失败同样意味着用户没有得到正确结果，因此失败 case 应计入质量指标分母。
- 聚合报告至少包含 dataset、Prompt、model、准确率、失败样例、P50/P95、token 与成本。
- 同一份报告不能混合不同模型或 Prompt 版本，否则聚合指标失去解释性。
- Mock transport 可以验证协议和评估程序，但不能证明真实模型质量、真实网络延迟或真实费用。

### LangChain 与原生实现

LangChain Expression Language（LCEL）把组件抽象为 Runnable，并使用 `|` 构造执行序列：

```text
PromptTemplate | RunnableLambda | StructuredResponse
```

`|` 本质上是对象组合，并不是模型特有语法。Runnable 提供统一的 invoke、ainvoke、batch、配置和 callback 扩展点。

| 对比维度 | 原生实现 | LangChain 实现 |
| --- | --- | --- |
| 协议透明度 | 请求、schema 和异常完全显式 | 取决于封装层次，过度使用适配器会隐藏机制 |
| 编排方式 | 普通 Python 方法调用 | Runnable 可组合并统一支持 batch/config |
| 可观测性 | 需要自行传递 trace 上下文 | callbacks 和 Runnable config 提供扩展点 |
| 依赖成本 | 依赖少、控制精确 | 即使只用 core 也会带来传递依赖和版本变化 |
| 迁移风险 | 业务接口完全自有 | 业务层深度依赖 Runnable 类型会提高迁移成本 |

本阶段让 LangChain 复用手写的 `StructuredOutputClient`：框架负责编排，原生客户端继续负责 HTTP、schema、校验和错误映射。这样可以学习框架价值，同时保留对底层机制的理解。

## Java 对照与关键差异

| Java 经验 | Python / LLM 工程对应与差异 |
| --- | --- |
| HTTP client + service class | `httpx.AsyncClient` + 能力客户端；协程等待网络时不会占用一条业务线程 |
| DTO / record | dataclass 或 Pydantic model；后者同时提供运行时校验和 JSON Schema |
| Jackson 反序列化 | `response.json()` 只得到动态结构，仍需显式收窄或 Pydantic 校验 |
| `CompletableFuture` pipeline | `async`/`await` 或 LangChain Runnable；异常传播和取消语义需要明确设计 |
| Resilience4j retry | 自定义 RetryPolicy 或成熟库；是否可重试仍取决于协议和幂等性 |
| Bean Validation | Pydantic 校验模型输入，也适用于不可信的模型工具参数 |
| JUnit parameterized tests | pytest parametrization；依赖可以用普通函数参数和可调用对象注入 |
| Micrometer metrics | 本阶段先生成调用指标和 Evaluation 报告，后续再接 tracing/observability 平台 |

## 工程设计取舍

- 不绑定单一供应商：API key、base URL、model 和价格均由调用方配置。
- 先原生后框架：任务 01–07 手写核心机制，任务 08 才引入 `langchain-core`。
- 使用组合而非客户端继承：不同能力共享 transport，但保留独立、短小的学习模块。
- 自动化测试注入 HTTP transport、时钟、sleep 和随机数，使错误、延迟和重试可以确定性验证。
- 真实 Evaluation 入口从环境变量读取 API Key，用于请求鉴权，不把密钥写入报告。

## 真实模型评测基线

使用 [`sentiment-baseline-30` v1.0.0](../datasets/task_09_sentiment_baseline_30.json)、`sentiment-classification` v1 和模型标识 `gpt-6.2-sol`。真实评测使用普通文本输出和提示词约束，不向模型发送标准答案。

| 记录 | 成功 / 匹配 | P50 / P95 | 输入 / 输出 token | 估算成本 |
| --- | --- | --- | --- | --- |
| [仓库留档报告](../reports/sentiment-baseline.json) | 30/30 · 30/30 | 1.84 s / 3.20 s | 1,381 / 150 | $0.0017048 |
| 另一次手动反馈的结果 | 30/30 · 30/30 | 1.98 s / 11.36 s | 28,648 / 150 | $0.0235184 |

两份记录的延迟与输入用量不同，不合并统计；差异原因未核实。估算采用输入 $0.8、输出 $4（USD / 百万 token），不区分缓存计费，实际费用以服务商账单为准。30/30 只说明这组标签样本全部匹配，不能推出生产准确率或延迟承诺。

## 已知边界

- 任务 07 的 3 条样本用于教学和冒烟；任务 09 的 30 条样本用于初始基线，不能代表生产任务覆盖度。
- Streaming 测试验证了 SSE 状态机，但没有覆盖真实公网分块、代理缓冲和连接中断行为。
- Tool Calling 测试验证了执行循环，不代表模型的工具选择和参数生成准确率已经达标。
- 当前 LangChain 示例只覆盖 LCEL 核心抽象，没有为了使用框架而引入完整生态。
- Rate limiter、分布式 tracing、持久化 usage 和生产级密钥管理留待后续工程阶段。

## 验收结论

Phase 02 已形成从原生调用、Streaming、Structured Output、Function Calling、可靠性，到 Prompt 版本、Evaluation 和 LangChain 对照的完整机制闭环。代码与 Mock 测试已验收，真实端点的文本生成与评测链路也已通过基线验证。Phase 02 至此收尾；真实评测不覆盖 Streaming、Structured Output 或 Tool Calling 的线上兼容性。
