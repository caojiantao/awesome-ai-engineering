# AI Knowledge Platform

## 定位

企业级知识处理、检索与智能问答平台，重点验证 RAG 技术深度、检索优化、数据处理和权限隔离能力。

## 目标与核心能力

- 多格式解析、清洗、去重、增量索引与失败重试。
- Chunking、Embedding、向量检索、Hybrid Search、Reranker 和 Query Rewrite。
- Advanced RAG、Agentic Retrieval、多轮问答与引用溯源。
- 用户、知识库和文档级权限隔离；检索前过滤而非只在回答层过滤。
- 异步任务、缓存、日志、监控、trace 与成本统计。
- RAG Evaluation：Recall@K、MRR、引用正确率、答案忠实度与人工抽检。

## 建议里程碑

1. 单格式、单知识库的 ingest–retrieve–answer vertical slice。
2. 版本化评测集和 baseline。
3. 增量索引、多格式与权限模型。
4. Hybrid/Reranker/Rewrite 消融优化。
5. 异步化、可观测性、性能和安全验证。

## 验收方向

固定数据集上的质量指标达到预设阈值；引用可回溯；跨租户测试零泄漏；增删改正确传播；报告吞吐、P95、失败率、恢复能力和单次问答成本。

当前仅保留项目说明。开始实现时再创建独立 `pyproject.toml`、`src/`、`tests/` 和必要的 `docs/`。
