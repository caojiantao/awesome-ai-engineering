# Phase 04：Agent 工程

## 目标

从手写 Agent loop 到 LangGraph 状态图，构建具备工具调用、状态管理、持久化、故障恢复和 Human-in-the-Loop 的 Agent。

## 知识与深度

- **深入理解：** ReAct、Agent loop、终止条件与 Tool Calling 控制边界。
- **掌握：** MCP、工具契约、Memory 的类型与生命周期。
- **深入理解：** LangGraph State、Node、Edge 与 Conditional Routing。
- **掌握：** Checkpoint、Persistence、恢复、审批和 Agent Evaluation。

## 实践任务

手写一个有限步 Agent loop，接入本地工具与一个 MCP 能力；随后改造为 LangGraph，在关键操作前暂停审批，对节点注入失败并从 checkpoint 恢复。

## 验收标准

- Agent 在成功、无解、工具失败、重复调用和超预算时都能确定终止。
- 恢复执行不重复外部副作用；状态 schema、checkpoint 与审计轨迹一致。
- 审批支持批准、修改、拒绝和超时，未经授权不执行高风险工具。
- 报告任务成功率、工具调用准确率、步骤数、P95 与成本。

**交付物：** 手写版、LangGraph 版、MCP 工具、恢复/审批测试和 Evaluation 报告。详见 [总路线图](../ROADMAP.md)。
