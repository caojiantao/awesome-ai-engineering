# AI Software Engineering Agent

## 定位

面向软件研发与运维的智能 Agent 系统，将任务理解、诊断、修改、测试、审核和部署验证组织为可恢复、可审计的状态化工作流。

## 目标工作流

```text
异常日志 / 告警 / 用户任务
→ 理解与计划
→ 获取代码、配置和日志上下文
→ 形成并审核修复方案
→ 在沙箱修改代码并执行测试
→ 生成变更报告 / Pull Request
→ 人工审核
→ 测试环境部署与验证
```

## 核心能力

- LangGraph State/Node/Edge、Conditional Routing、Checkpoint 与 Persistence。
- MCP 接入代码仓库、日志、测试和受控命令行工具。
- Planning、任务拆解、代码分析、修改、测试和审查。
- Durable Execution、失败恢复、幂等副作用和 Human-in-the-Loop。
- Agent Evaluation、Tracing、Observability，以及成功率、成本和时延统计。

## 安全边界

- 默认最小权限，读与写、测试与部署使用不同能力和授权。
- 命令在隔离沙箱中通过 allowlist、资源限制和超时执行。
- 生产环境变更必须人工审批；初始化目标流程只自动到测试环境。
- Prompt、工具输出和仓库内容均视为不可信输入；关键操作完整审计。

## 验收方向

使用固定真实任务集统计成功率、工具调用准确率、P95、成本和人工介入率；通过进程中断、工具失败和重试验证恢复；通过 injection、越权和危险命令集合验证安全边界。

当前仅保留项目说明。实现时从只读诊断 vertical slice 开始，再逐步开放沙箱写入、测试和 PR 集成。
