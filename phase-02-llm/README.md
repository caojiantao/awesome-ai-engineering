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

## 验收标准

- 切换兼容服务不影响业务层；超时、限流、断流和坏响应可诊断。
- Tool 参数严格校验，未知或高风险工具默认拒绝，循环有步骤与预算上限。
- 指标报告包含模型、prompt、数据集版本和失败样例。
- 能具体说明框架带来的收益、隐藏的机制和供应商锁定风险。

**交付物：** 原生版、框架版、测试、Evaluation 报告和对比复盘。详见 [总路线图](../ROADMAP.md)。
