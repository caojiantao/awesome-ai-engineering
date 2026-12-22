# Phase 03：RAG 工程

## 目标

设计、实现、评估并优化完整 RAG 系统，把“感觉回答不错”转化为检索与生成的可量化证据。

## 知识与深度

- **深入理解：** Embedding、距离度量、索引、原生 RAG 与 Evaluation。
- **掌握：** 解析、清洗、Chunking、元数据、增量索引和向量数据库。
- **深入理解：** Hybrid Search、Reranker、Query Rewrite 的效果与成本权衡。
- **掌握：** LangChain/LlamaIndex RAG、Advanced RAG 与 Agentic Retrieval。

## 实践任务

先实现可追踪的 ingest → retrieve → generate 原生链路，再迁移一种向量库和框架；基于固定数据集逐项加入 Hybrid Search、Reranker、Query Rewrite，完成消融实验，最后处理多跳查询。

## 验收标准

- 索引幂等，chunk 可追溯，删除和更新能正确传播。
- 回答引用可定位到原文，越权文档不能进入检索候选。
- 自动报告 Recall@K、MRR、引用正确率、忠实度、P95 和成本，并有人审抽检。
- 每项高级策略都有相对 baseline 的收益与代价，不因技术流行而默认启用。

**交付物：** RAG 服务、版本化评测集、消融报告、失败案例和优化复盘。详见 [总路线图](../ROADMAP.md)。
