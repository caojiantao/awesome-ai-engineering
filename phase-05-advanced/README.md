# Phase 05：高级 Agent 与 AI Engineering

## 目标

从“Agent 能完成任务”提升到“系统可长期、安全、经济地运行”，形成生产级架构和治理能力。

## 知识与深度

- **深入理解：** Workflow/Agent 边界、Durable Execution、幂等、补偿与恢复。
- **掌握：** Planning、任务拆解；Multi-Agent 只在单 Agent 不足时引入。
- **深入理解：** Evaluation、Tracing、Observability 与版本化回归。
- **深入理解：** Prompt injection、权限、沙箱、审计与最小权限。
- **掌握：** 模型路由、缓存、限流、SLO、成本与性能优化。

## 实践任务

为一个长任务实现 hybrid workflow，加入持久化、幂等副作用、人工审批和故障恢复；建立 traces 与指标；执行 kill/restart、工具故障、prompt injection、越权和负载测试。

## 验收标准

- 能以确定性、风险、成本和可测试性解释 workflow/agent 选择。
- 进程重启后任务可恢复，无重复危险操作；失败有重试上限与补偿策略。
- 安全集合中默认拒绝越权，命令受沙箱/allowlist 限制，关键动作全部审计。
- 有版本化任务集、SLO 和回归门禁；质量、P95、成功率和单位任务成本可追踪。

**交付物：** reference architecture、威胁模型、运行手册、故障/安全/负载/Evaluation 报告。详见 [总路线图](../ROADMAP.md)。
