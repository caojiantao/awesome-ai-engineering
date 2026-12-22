# 架构演进指南

本文描述学习仓库应如何随阶段演进，不规定一次性搭建的“大而全”架构。

## 演进路径

```text
Phase 01  Typed Python + Async API + Tests
    ↓
Phase 02  Provider-neutral LLM Port + Tool Runtime + Eval
    ↓
Phase 03  Ingest → Index → Retrieve → Rerank → Generate → Evaluate
    ↓
Phase 04  Explicit State Graph + Checkpoint + Human Approval
    ↓
Phase 05  Durable Execution + Policy/Sandbox + Tracing + SLO
    ↓
Phase 06  Domain Services + PostgreSQL/Redis/Vector DB + Operations
```

## 稳定边界

- **Domain/Application：** 业务规则与用例，不依赖具体模型厂商。
- **Ports：** LLM、Embedding、Retriever、Tool、Checkpoint 等能力接口。
- **Adapters：** OpenAI-compatible endpoint、LangChain、数据库和 MCP 的具体适配。
- **Evaluation：** 数据集、评分器和报告与运行时解耦，但使用相同输入输出契约。
- **Operations：** 配置、日志、metrics、trace、审计和安全策略横切各层。

这不是要求每个练习都使用完整 Clean Architecture。小实验保持简单；当出现第二种实现、外部副作用或独立测试需求时再抽象接口。

## 技术引入时机

| 技术 | 首次引入 | 原因 |
| --- | --- | --- |
| FastAPI / Pydantic / pytest | Phase 01 | 建立 API、模型和测试基线 |
| OpenAI-compatible API | Phase 02 | 先理解原生协议并避免供应商绑定 |
| LangChain | Phase 02 后半 | 与已经完成的原生实现对照 |
| pgvector 或 Milvus | Phase 03 | 有检索规模、过滤或运维需求后引入 |
| LangGraph / MCP | Phase 04 | 状态图和工具协议成为真实需求时引入 |
| PostgreSQL / Redis | Phase 04–06 | 持久化、队列、缓存或分布式协调需要时引入 |
| A2A / Multi-Agent | Phase 06 扩展 | 单 Agent baseline 证明不足后引入 |

## 关键质量属性

- **可替换：** 模型、Embedding 和存储通过稳定契约替换。
- **可恢复：** 外部副作用具有幂等键，checkpoint 与审计可关联。
- **可观测：** request/task/trace 关联，记录质量、token、成本、延迟和错误。
- **安全：** 默认最小权限；不可信输入与指令隔离；高风险动作需审批。
- **可评估：** 版本化输入、输出、模型、prompt、tool 与指标，支持回归。

综合项目的具体部署拓扑与数据模型应在需求明确后设计，本次初始化不提前确定微服务数量或基础设施。
