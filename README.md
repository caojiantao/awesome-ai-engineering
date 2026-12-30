# Awesome AI Engineering

一套面向资深后端工程师的 AI Engineering 系统化学习仓库。目标不是停留在 AI API 调用，而是逐步具备独立设计、开发、评估和交付生产级 AI 应用与 Agent 系统的能力。

## 学习目标

- 以 Python 3.12+ 建立可靠、可测试的 AI 应用工程能力。
- 理解 LLM、RAG、Agent 的核心机制，并至少手写一次关键链路。
- 理解原生 API 与 LangChain、LangGraph、LlamaIndex 等框架抽象的关系。
- 用 Evaluation、Tracing 和 Observability 衡量效果、成本与可靠性。
- 将既有的软件工程和分布式系统经验迁移到企业级 AI 系统。

## 核心原则

> 原理自己掌握，核心机制自己实现，工程代码 AI 辅助，最终结果自己负责。

1. 原理优先，避免只会调用 API。
2. Function Calling、RAG 核心链路、Agent loop 等机制至少独立实现一次。
3. 理解机制后合理使用成熟框架，不重复造轮子。
4. 工程化与 Evaluation 贯穿全过程。
5. 逐阶段引入依赖，不绑定单一模型服务商，不为框架增加无谓复杂度。

## 学习路线

| 阶段 | 主题 | 核心交付 |
| --- | --- | --- |
| [Phase 01](phase-01-python/README.md) | Python 工程基础 | 可测试的异步 FastAPI 小型应用 |
| [Phase 02](phase-02-llm/README.md) | LLM 应用开发 | Provider-neutral LLM 客户端与 Tool Calling 应用 |
| [Phase 03](phase-03-rag/README.md) | RAG 工程 | 可评估、可优化的完整 RAG pipeline |
| [Phase 04](phase-04-agent/README.md) | Agent 工程 | 可恢复、可人工介入的状态化 Agent |
| [Phase 05](phase-05-advanced/README.md) | 高级 Agent 与治理 | 生产级可靠性、安全和评估方案 |
| [Phase 06](phase-06-projects/README.md) | 综合实战 | 两个端到端项目与 Multi-Agent 扩展 |

详细学习单元、深度、实践和验收标准见 [ROADMAP.md](ROADMAP.md)。

## 使用方式

1. 按阶段推进；每个阶段先阅读 README，再把任务拆成小步。
2. 每项实践先写需求、验收标准和 Evaluation baseline，再编码。
3. 核心机制先用原生能力实现，记录设计取舍，再引入框架重构对比。
4. 每步都保留测试、指标和复盘证据；不能验证的结论明确标注。
5. 各实践项目在启动时独立创建 `pyproject.toml`、`src/` 和 `tests/`，不共享全局环境。各阶段应能独立安装、运行和测试，默认不跨阶段导入或安装其他阶段。

开始前建议阅读 [学习指南](docs/learning-guide.md)、[架构演进](docs/architecture.md)与[术语表](docs/glossary.md)。

## 当前范围

Phase 01 已完成异步 FastAPI 工程练习；Phase 02 已完成 LLM 工程练习与[真实模型评测基线](phase-02-llm/docs/learning-summary.md#真实模型评测基线)。Phase 03 已启动离线词法检索基线；Phase 04–06 尚未实现。
