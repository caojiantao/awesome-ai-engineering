# Phase 02：LLM 应用开发

## 目标

先基于 OpenAI-compatible 原生 API 理解 LLM 调用，再用框架重构，交付具备 Structured Output、Tool Calling、容错与基础 Evaluation 的应用。

## 知识与深度

- **了解：** 模型生成机制、Messages、Token、Context Window 与参数影响。
- **掌握：** Prompt、Streaming、Structured Output、限流、重试、成本和延迟。
- **深入理解：** Tool Calling 的 schema、决策、执行、结果回传与安全边界。
- **掌握：** LangChain 核心抽象及其与原生 API 的对应关系。

## 实践任务

1. 编写可替换 endpoint/model 的异步 LLM client。
2. 完成结构化信息抽取及 schema 失败恢复。
3. 手写 Tool Calling loop，再用 LangChain 实现等价版本。
4. 建立 golden dataset，对质量、结构化准确率、工具准确率、P95、token 和成本做回归。

本阶段按学习能力拆分模块：`ResponsesTransport` 共享认证、model 与连接池；`TextGenerationClient`、`StreamingClient` 和 `StructuredOutputClient` 分别对应一个学习步骤。客户端通过组合共享 transport，不使用继承，也不复制 HTTP 基础设施。

文件名与任务编号保持一致，便于按顺序阅读和定位测试：

| 学习任务 | 实现文件 | 测试文件 |
| --- | --- | --- |
| 任务 01：原生 Responses API | `task_01_text_generation.py` | `test_task_01_text_generation.py` |
| 任务 02：Streaming 与 SSE | `task_02_streaming.py` | `test_task_02_streaming.py` |
| 任务 03：Structured Output | `task_03_structured_output.py` | `test_task_03_structured_output.py` |
| 任务 04：Function Calling | `task_04_tool_calling.py` | `test_task_04_tool_calling.py` |
| 任务 05：可靠性与执行预算 | `task_05_reliability.py` | `test_task_05_reliability.py` |
| 任务 06：Prompt 与调用指标 | `task_06_prompt_metrics.py` | `test_task_06_prompt_metrics.py` |
| 任务 07：原生 Evaluation | `task_07_evaluation.py` | `test_task_07_evaluation.py` |
| 任务 08：LangChain 对照重构 | `task_08_langchain.py` | `test_task_08_langchain.py` |
| 任务 09：真实服务 Evaluation | `task_09_live_evaluation.py` | `test_task_09_live_evaluation.py` |

`models.py` 和 `transport.py` 是多个任务共同使用的基础设施，因此不绑定某个任务编号。

### 任务 01：原生 Responses API 客户端

本步不使用官方 SDK 或 LangChain，直接通过 HTTP 理解协议边界。

- 使用 `POST /v1/responses` 发送 `model` 与文本 `input`。
- `base_url`、model 和 API key 均由调用方提供，不在业务代码中绑定供应商。
- 将原始 JSON 收窄为稳定的 `TextResponse`，提取文本与 token usage。
- 区分 HTTP 错误与成功响应结构错误，不把坏响应伪装成空文本。
- 使用注入的 HTTP transport 验证协议，不需要真实密钥；该测试不等价于真实服务集成测试。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 请求 URL、认证头和 JSON 正确；多段文本按顺序拼接；usage 正确解析；429、非 JSON 和缺字段响应均产生可诊断异常；资源能通过 `async with` 释放。

依据：[OpenAI Text generation guide](https://developers.openai.com/api/docs/guides/text) 与 [Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create)。

### 任务 02：Streaming 与 SSE

- 请求增加 `stream: true`，通过 HTTP streaming 消费 SSE，而不是等待完整响应。
- 只向业务层暴露 `response.output_text.delta` 的文本增量，忽略无关语义事件。
- `response.completed` 是完整性标志；HTTP 200 后意外断流必须报错，不能把部分文本当作完整答案。
- 将 `error`、`response.failed`、非法 JSON 和非法 delta 转换为可诊断异常。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 测试证明请求开启 streaming、文本按事件增量交付、完成事件正常结束、错误事件可读、缺少完成事件和畸形事件均失败。Mock transport 验证协议状态机，但不等价于真实公网分块行为。

依据：[OpenAI Streaming API responses guide](https://developers.openai.com/api/docs/guides/streaming-responses) 与 [Streaming events reference](https://developers.openai.com/api/reference/resources/responses/streaming-events)。

### 任务 03：Structured Output

- 使用 Pydantic model 生成 JSON Schema，并通过 `text.format`、`type: json_schema`、`strict: true` 请求结构化结果。
- 客户端仍使用 Pydantic 二次解析，校验范围、额外字段及 schema 之外的业务规则。
- 将正常完成、明确拒绝、未完整生成、HTTP 错误和模型数据校验失败区分为不同异常。
- 返回泛型 `StructuredResponse[T]`，让业务层获得静态类型和 token usage，而不是操作未约束字典。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 请求包含严格 schema；合法 JSON 转成指定 Pydantic 类型；越界字段值被拒绝；refusal 与 incomplete 可单独处理。协议测试不证明所选真实模型支持 Structured Outputs，真实集成时仍需核对模型能力。

依据：[OpenAI Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs)。

### 任务 04：Function Calling 执行循环

- 用 Pydantic 参数模型生成严格 function tool schema，并在执行前再次校验模型参数。
- 保存模型的原始 `function_call`，执行本地工具，再以相同 `call_id` 回传 `function_call_output`。
- 循环处理后续工具请求，直到模型返回最终文本；总工具调用数具有明确上限。
- 未注册工具默认拒绝；坏参数、工具异常和超过调用上限分别产生可诊断异常。
- Tool Calling 只是模型提出调用建议，实际代码执行权始终属于应用。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 测试覆盖 schema、两轮请求、参数解析、结果回传、最终文本、未知工具、非法参数、工具异常和循环上限。本步骤使用可控协议响应，不代表模型工具选择准确率已经得到真实评估。

依据：[OpenAI Function Calling guide](https://developers.openai.com/api/docs/guides/function-calling)。

### 任务 05：可靠性与执行预算

- 普通 JSON 请求对临时 `429`/`503` 执行有限重试，优先遵守服务端重试延迟，否则使用带 jitter 的指数退避。
- 遵守 `x-should-retry: false`，限制重试次数与等待上限；不可恢复错误立即返回。
- 已开始输出的 Streaming 请求不自动重放，避免部分文本重复和额外计费。
- Tool Calling 同时限制单次工具执行时间、全任务 deadline 和工具调用总数。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 测试覆盖服务端重试延迟、停止重试头、指数退避上限、单工具超时与全任务 deadline。测试注入 sleep，不真实等待，也不声称已验证供应商限流行为。

依据：[OpenAI Rate limits guide](https://developers.openai.com/api/docs/guides/rate-limits)。

### 任务 06：Prompt 版本、生成参数与调用指标

- 使用带名称和版本的 `PromptTemplate`，使实验结果能追溯到具体 Prompt。
- 严格检查模板变量，防止缺失变量或无效变量悄悄进入请求。
- 显式管理 `temperature`、`max_output_tokens` 和可选 `top_p`，并在发送前验证范围。
- 使用单调时钟测量调用延迟，根据服务端 token usage 和外部价格配置估算成本。
- 价格不写死在模型客户端中，切换模型或供应商时由调用方提供相应配置。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 测试覆盖 Prompt 渲染与变量错误、生成参数边界、请求 payload、确定性延迟测量，以及输入/输出 token 分开计价。成本是基于调用方价格配置的估算值，不代表供应商最终账单。

### 任务 07：Golden Dataset 与原生 Evaluation

- 使用带名称、版本和稳定 case ID 的 JSON golden dataset，确保结果可复现、失败样例可定位。
- 先实现透明的 Exact Match baseline，再根据实际任务引入分类 F1、LLM-as-a-Judge 或人工评估。
- 汇总准确率、失败样例、P50/P95、输入/输出 token 和估算成本。
- 报告只允许聚合同一 Prompt 版本和模型的结果，避免产生不可解释的混合指标。
- 顺序执行 baseline，避免评估程序本身制造限流；后续并发必须配置明确上限。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 数据集结构和 case ID 可校验；调用失败计入准确率分母并保留错误；百分位、token 与成本聚合正确；报告可写为 UTF-8 JSON。本任务用离线样例验证 Evaluation 机制；真实端点评测见任务 09。

### 任务 08：LangChain 对照重构

- 使用 LangChain Expression Language（LCEL）组合 `PromptTemplate` 与异步模型调用步骤。
- 保留手写的 `StructuredOutputClient` 作为协议和校验层，避免遗忘 Responses API 的实际机制。
- 使用 Runnable config 传递 tracing 配置，通过 `abatch` 获得有并发上限的批处理能力。
- 只引入 `langchain-core`，当前不需要 `langchain-openai` 或完整 `langchain` 包。

原生实现与 LangChain 在协议透明度、编排、可观测性、依赖成本和锁定风险方面的完整对比，见 [学习总结](docs/learning-summary.md)。

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** LCEL 正确渲染 Prompt，并继续生成经过 Pydantic 校验的结构化结果；变量错误在调用模型前失败；批处理遵守并发上限；原生 Structured Output 测试继续通过。

### 任务 09：真实服务 Evaluation 与阶段收尾

- 通过环境变量配置 API key、OpenAI-compatible base URL、model 和 token 单价，不提交密钥或绑定供应商。
- 将版本化 Prompt、调用指标和 golden dataset 串成真实 Evaluation 入口。
- 报告记录 dataset、Prompt、model、准确率、失败样例、延迟、token 与估算成本，但不包含 API key。

运行前设置：

```bash
export LLM_API_KEY="..."
export LLM_BASE_URL="https://your-provider.example/v1"
export LLM_MODEL="your-model"
export LLM_INPUT_PRICE_PER_MILLION="0"
export LLM_OUTPUT_PRICE_PER_MILLION="0"
```

如果供应商不计费或暂不评估价格，可以明确设置为 `0`，不要省略，以表示这是有意选择。执行：

```bash
.venv/bin/python -m ai_engineering_phase_02.task_09_live_evaluation \
  --dataset datasets/task_09_sentiment_baseline_30.json \
  --report reports/sentiment-run.json
```

命令默认实时显示每条样本的请求进度、结果和耗时；使用 `--quiet` 可关闭进度，仅保留最终摘要。

**本步验收：** 自动化测试验证 dataset、客户端和报告链路，但使用的是 Mock transport；只有使用真实服务运行上述命令后，才能记录真实模型质量、网络延迟和成本结果。

## 阶段完成状态

- [x] 原生 Responses API 与 Streaming
- [x] Structured Output 与手写 Function Calling loop
- [x] 重试、deadline、工具超时和安全边界
- [x] Prompt 版本、生成参数、token、延迟与成本模型
- [x] Golden dataset 与原生 Evaluation runner
- [x] LangChain LCEL 对照重构
- [x] 使用目标真实模型生成并保存 [baseline 报告](reports/sentiment-baseline.json)

## 验收标准

- 切换兼容服务不影响业务层；超时、限流、断流和坏响应可诊断。
- Tool 参数严格校验，未知或高风险工具默认拒绝，循环有步骤与预算上限。
- 指标报告包含模型、prompt、数据集版本和失败样例。
- 能具体说明框架带来的收益、隐藏的机制和供应商锁定风险。

核心原理、Java 对照、工程取舍与阶段边界见 [学习总结](docs/learning-summary.md)。

**交付物：** 原生版、框架版、测试、Evaluation 报告和对比复盘。详见 [总路线图](../ROADMAP.md)。
