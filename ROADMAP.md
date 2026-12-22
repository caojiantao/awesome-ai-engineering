# AI Engineering Roadmap

路线图采用“内容—目的—深度—实践—验收”结构。深度分为：**了解**（能解释用途和边界）、**掌握**（能独立实现和排错）、**深入理解**（能解释机制、权衡并优化）。时间不设硬性周数，以验收证据而非学习时长作为晋级条件。

## Phase 01：Python 工程基础

| 学习内容 | 目的 | 深度 | 实践任务 | 验收标准 |
| --- | --- | --- | --- | --- |
| 语法、容器、迭代器、函数、OOP、dataclass | 从 Java 心智模型迁移并写出 Pythonic 代码 | 掌握 | 实现配置加载与任务队列领域模型 | 能解释可变对象、引用、迭代协议；静态检查和单测通过 |
| 类型注解、Protocol、Generic | 用类型约束接口并降低重构风险 | 掌握 | 为 service/repository 边界建模 | 类型检查无错误；能说明 Protocol 与继承的取舍 |
| 模块、包、虚拟环境、`pyproject.toml` | 建立可复现的独立项目 | 掌握 | 创建标准 `src` layout 项目 | 新环境可按 README 完成安装和测试 |
| asyncio、Task、Queue、超时与取消 | 支撑 LLM I/O 密集型并发 | 深入理解 | 实现限并发批处理器 | 并发、超时、取消、局部失败测试通过且无任务泄漏 |
| Pydantic、FastAPI | 构建类型安全 API | 掌握 | 提供任务提交、查询与流式进度接口 | OpenAPI 正确；校验、错误码、异步行为有测试 |
| pytest、日志、调试、异常设计 | 建立可诊断、可回归的工程基线 | 掌握 | 单元和集成测试，结构化日志 | 核心路径与异常路径均有测试；日志不泄露敏感信息 |

**阶段交付：** 一个不依赖 LLM 的异步任务 API；包含设计说明、运行命令、测试和复盘。通过 [Phase 01 验收](phase-01-python/README.md) 后进入下一阶段。

## Phase 02：LLM 应用开发

| 学习内容 | 目的 | 深度 | 实践任务 | 验收标准 |
| --- | --- | --- | --- | --- |
| Transformer/生成基本机制、Messages、Token、Context Window | 理解模型能力和限制 | 了解 | 对同一任务比较 prompt 与上下文策略 | 能解释 token 预算、截断和幻觉来源 |
| OpenAI-compatible API、Streaming | 掌握请求、响应和增量事件机制 | 掌握 | 编写 provider-neutral 异步客户端 | 可切换兼容 endpoint；流式中断、超时、重试有测试 |
| Prompt Engineering、版本管理 | 形成可复现的提示设计 | 掌握 | 为分类/抽取任务建立 prompt 版本 | 固定数据集上记录质量、延迟、token 与成本 |
| Structured Output | 获得可验证的机器输出 | 掌握 | 用 schema 实现信息抽取 | schema 合法率与字段准确率达到预设阈值，失败可恢复 |
| Function/Tool Calling | 理解模型决策与程序执行边界 | 深入理解 | 手写 tool schema、dispatch、结果回传循环 | 工具选择/参数准确率可统计；未知工具、坏参数安全失败 |
| 限流、重试、幂等、成本和延迟 | 应对真实服务约束 | 掌握 | 增加 rate limiter、退避与 usage 统计 | 故障注入下无无限重试；P50/P95、错误率可观测 |
| LangChain 核心抽象 | 对照原生实现理解框架价值 | 掌握 | 用 LangChain 重构一条已实现链路 | 对比代码、扩展性、观测和锁定风险，不以框架替代解释 |
| LLM Evaluation | 从“能运行”转为效果驱动 | 掌握 | 建立小型 golden dataset 与回归脚本 | 输出准确率、结构化成功率、延迟和成本报告 |

**阶段交付：** 带 Structured Output、Tool Calling、容错和 Evaluation 的 LLM 应用；真实模型验证依赖凭据时必须记录环境与模型版本。

## Phase 03：RAG 工程

| 学习内容 | 目的 | 深度 | 实践任务 | 验收标准 |
| --- | --- | --- | --- | --- |
| Embedding、距离度量、向量索引 | 理解语义检索及近似搜索权衡 | 深入理解 | 对样本文档生成向量并比较 cosine/dot product | 能解释归一化、维度、召回与索引参数影响 |
| 文档解析、清洗、Chunking、元数据 | 建立高质量索引输入 | 掌握 | 实现可追踪的 ingest pipeline | 重复执行幂等；chunk 可回溯文档与位置；坏文档隔离 |
| 原生 RAG | 掌握检索到生成的核心链路 | 深入理解 | 不依赖 RAG 框架实现 indexing/retrieval/generation | 每步可替换、可观测；回答包含可验证引用 |
| Vector DB、pgvector/Milvus | 理解存储、过滤和规模化能力 | 掌握 | 先用轻量存储，再迁移一种向量库 | 数据隔离和 metadata filter 正确；记录性能基线 |
| LangChain/LlamaIndex RAG | 学习成熟组件与抽象边界 | 掌握 | 重构原生 pipeline 并做等价对比 | 指标不回退；能指出抽象收益和限制 |
| Hybrid Search、Reranker、Query Rewrite | 改善词法/语义召回与排序 | 深入理解 | 逐项做消融实验 | 报告 Recall@K、MRR、延迟和成本变化 |
| Advanced RAG、Agentic Retrieval | 处理多跳、复杂与歧义问题 | 掌握 | 实现路由或多轮检索策略 | 复杂问题集成功率提升，且有停止条件和预算上限 |
| RAG Evaluation | 量化检索与生成质量 | 深入理解 | 构建 query–relevant-doc–answer 数据集 | 自动计算 Recall@K、MRR、引用正确率与忠实度；人工抽检 |

**阶段交付：** 具有增量索引、Hybrid Search、Reranker、引用与评估报告的 RAG 服务，并提供组件消融结论。

## Phase 04：Agent 工程

| 学习内容 | 目的 | 深度 | 实践任务 | 验收标准 |
| --- | --- | --- | --- | --- |
| Agent loop、ReAct、Tool Calling | 理解推理、行动、观察的控制循环 | 深入理解 | 手写有步数和预算限制的执行循环 | 能处理工具失败、重复调用、无解和提前终止 |
| Tool 设计与 MCP | 标准化能力暴露和上下文边界 | 掌握 | 实现本地工具并通过 MCP 接入一个外部能力 | schema 清晰；超时、鉴权和错误映射可验证 |
| Memory | 区分工作记忆、会话记忆和长期记忆 | 掌握 | 实现上下文压缩与持久化策略 | 跨轮任务正确；可删除、隔离且不无限增长 |
| LangGraph State/Node/Edge/Conditional Routing | 构建显式、可测试的状态机 | 深入理解 | 将手写 loop 重构为状态图 | 节点可独测；路由确定；状态 schema 有版本意识 |
| Checkpoint、Persistence、恢复 | 支撑长任务和故障恢复 | 掌握 | 在指定节点注入失败并恢复 | 恢复后不重复副作用；状态和执行记录一致 |
| Human-in-the-Loop | 将高风险决策交由人工控制 | 掌握 | 在工具执行前加入审批与修改入口 | 拒绝、批准、超时路径完整；审批信息可审计 |
| Agent Evaluation | 衡量任务而非单次回答 | 掌握 | 建立任务集和轨迹评分 | 统计任务成功率、工具准确率、步骤数、成本和时延 |

**阶段交付：** 一个状态化、可持久化、可恢复、支持审批的 Agent，附轨迹和 Evaluation 报告。

## Phase 05：高级 Agent 与 AI Engineering

| 学习内容 | 目的 | 深度 | 实践任务 | 验收标准 |
| --- | --- | --- | --- | --- |
| Workflow 与 Agent 边界 | 在确定性和灵活性间合理选型 | 深入理解 | 为同一业务设计 workflow/agent/hybrid 三案 | 用风险、成本、可测性说明选择，不滥用 Agent |
| Planning、任务拆解、Multi-Agent | 处理复杂任务并控制协作开销 | 掌握 | 实现 planner–executor，Multi-Agent 仅在指标需要时引入 | 计划可验证、可重规划；对比单 Agent baseline |
| 长任务与 Durable Execution | 保证跨进程可靠推进 | 深入理解 | 实现幂等副作用、重试、补偿和恢复 | kill/restart 测试后状态一致，无重复危险操作 |
| Evaluation、Tracing、Observability | 定位质量、成本与性能问题 | 深入理解 | 建立数据集、trace 与指标看板方案 | 可按 prompt/model/tool 版本回归；trace 可关联业务结果 |
| Prompt/Model/Tool 安全、权限、沙箱 | 限制不可信输入和高风险动作 | 深入理解 | 做 prompt injection 与越权攻击演练 | 默认拒绝、最小权限、命令 allowlist、审批和审计有效 |
| 成本、性能、可靠性治理 | 达到生产服务约束 | 掌握 | 缓存、模型路由、并发和降级实验 | 给出 SLO、错误预算；P95、成本与成功率满足目标 |

**阶段交付：** 一份生产级 Agent reference architecture 和经过故障、安全、负载、回归测试验证的最小系统。A2A 与大规模 Multi-Agent 留作 Phase 06 扩展。

## Phase 06：综合实战

### 项目一：AI Knowledge Platform

- **内容与目的：** 综合 ingest、检索、生成、权限和异步处理，交付企业知识问答平台。
- **深度：** RAG 与权限隔离深入理解；平台运维能力掌握。
- **实践：** 先完成单知识库 vertical slice，再加入增量索引、Hybrid Search、Reranker、Agentic Retrieval、异步任务和运营指标。
- **验收：** 数据集上的 Recall@K、MRR、忠实度达标；引用可溯源；跨租户访问测试为零泄漏；性能、稳定性、成本有报告。
- **说明：** [项目 README](phase-06-projects/ai-knowledge-platform/README.md)

### 项目二：AI Software Engineering Agent

- **内容与目的：** 将分析、计划、工具调用、改码、测试、审批和部署验证组织为可靠工作流。
- **深度：** Agent 状态、安全执行和可靠性深入理解。
- **实践：** 从只读诊断开始，逐步开放沙箱改码与测试，再接入 PR 和人工审批；生产变更不自动执行。
- **验收：** 固定任务集上的成功率、工具准确率、成本和时延达标；失败可恢复；所有关键动作有授权和审计；安全攻击集不能越权。
- **说明：** [项目 README](phase-06-projects/ai-software-engineering-agent/README.md)

### 进阶扩展：Multi-Agent Collaboration

- **内容与目的：** 学习委派、通信、A2A、共享/隔离状态和协作评估。
- **深度：** 掌握；协议细节按实际集成需要深入。
- **实践：** 在单 Agent baseline 上增加 planner、specialist、reviewer，并设计冲突处理和预算。
- **验收：** 复杂任务质量有统计显著收益，且收益覆盖额外成本与延迟；状态一致、循环受限、责任轨迹清晰。
- **说明：** [扩展 README](phase-06-projects/multi-agent-collaboration/README.md)

## 全程 Evaluation 证据

每个阶段至少保留：版本化测试集、baseline、目标阈值、运行环境、模型与 prompt 版本、结果报告和失败样例。LLM 关注结构化准确率与质量；RAG 关注 Recall@K、MRR、引用和忠实度；Agent 关注任务成功率、工具准确率、成本和步骤；综合项目再加入 P95、可用性、安全与权限隔离。指标阈值应在看到最终结果前确定，避免事后挑选。
