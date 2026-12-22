# Phase 06：综合实战项目

## 目标

将前五阶段能力整合到真实工程场景，以可运行系统和评估证据证明端到端交付能力。本阶段不一次性生成项目，按 vertical slice 小步推进。

## 项目

1. [AI Knowledge Platform](ai-knowledge-platform/README.md)：突出 RAG 深度、数据处理、权限和企业工程设计。
2. [AI Software Engineering Agent](ai-software-engineering-agent/README.md)：突出状态化 Agent、工具集成、可靠执行和安全治理。
3. [Multi-Agent Collaboration](multi-agent-collaboration/README.md)：在前两项成熟后进行的进阶扩展，不属于初始化后的必做实现。

## 通用实施顺序

需求与指标 → 威胁模型与架构 → 最小 vertical slice → 真实集成验证 → Evaluation baseline → 能力迭代 → 故障/安全/负载测试 → 部署与复盘。

## 通用验收

- 功能、效果、性能、稳定性、安全和成本均有预先定义的指标。
- 各项目独立管理依赖，具备 README、docs、src、tests 和 `pyproject.toml`（启动实现时创建）。
- 无 Mock 冒充真实集成；无法验证的环境或结果明确标注。
- 关键决策、权限变更、模型/Prompt/Tool 版本和执行轨迹可审计。
