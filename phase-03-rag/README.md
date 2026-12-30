# Phase 03：RAG 工程

## 目标

通过原生 RAG 实践，学习如何分别验证检索、生成和引用。

**阅读建议：** 第一次先看 Task 01–05，跑通检索、回答和评测；其余任务按需阅读。完整流程、实验结论和留待后续的工作见 [Phase 03 学习总结](docs/learning-summary.md)。

## 知识与深度

- **深入理解：** Embedding、距离度量、索引、原生 RAG 与 Evaluation。
- **掌握：** 解析、清洗、Chunking、元数据、增量索引和向量数据库。
- **深入理解：** Hybrid Search、Reranker、Query Rewrite 的效果与成本权衡。
- **掌握：** LangChain/LlamaIndex RAG、Advanced RAG 与 Agentic Retrieval。

## 实践任务

本学习版实现并验证原生 ingest → retrieve → generate 的关键环节，混合检索、重排、改写、持久化和权限过滤作为独立练习。向量库迁移、框架对照和多跳查询属于完整路线图，未作为本轮验收项。

### 任务 01：离线词法检索基线

先回答一个问题：**不调用模型，能不能找到正确文档？** 教学语料约定一行一段，切片保留文件名和原始行号；检索按中文相邻字对或英文词的重合数排序，不返回零分候选。每次重建内存快照，不需要数据库或 API Key。

```bash
cd phase-03-rag
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m ai_engineering_phase_03.task_01_retrieval \
  --corpus datasets/corpus --dataset datasets/retrieval_v1.json --k 3
.venv/bin/python -m pytest -q
```

`--k` 限制的是 chunk 数量。Recall@K 按命中的相关文档数计算并对每题取平均；MRR@K 取首个相关 chunk 的排名倒数，未命中计零。当前四题的 Recall@3、MRR@3 均为 **0.75**：「忘了口令怎么办？」和语料里的「密码重置」没有字面重合，这个失败样例用于后续对照语义检索。四条样本只用于教学，不代表实际检索质量。

### 任务 02：Embedding 与余弦相似度

复用任务 01 的语料、题目和评分规则。先批量把 6 个 chunk 转成向量，再把每条问题转成向量。索引把向量归一化，查询时用点积得到余弦相似度，排序后取前 K 个 chunk。这个版本是内存穷举，不需要向量数据库。

使用前面候选中权重较小的 `BAAI/bge-small-zh-v1.5`（中文检索模型），在本地 CPU 上运行。不需要 API Key 或中转站；首次加载可能需要下载权重。这个练习只验收中文检索，不把跨语言召回当作当前目标。

在 `phase-03-rag` 下执行：

```bash
.venv/bin/python -m pip install -e '.[local]'
.venv/bin/python -m ai_engineering_phase_03.task_02_semantic \
  --corpus datasets/corpus --dataset datasets/retrieval_v1.json --k 3
```

程序默认在 stderr 实时提示模型加载、文档向量化和逐题检索进度；stdout 仍是 JSON 报告。可用 `--quiet` 关闭脚本自己的提示。

报告并列显示 `lexical` 和 `semantic`。优先检查 `paraphrase` 是否排进前 K，以及另外三题的首个相关结果是否掉位。手工向量测试只验证实现。4 道题的本地 BGE 实跑中，Recall@3 和 MRR@3 均从 0.75 升到 1.00；`paraphrase` 找回了 `account.txt`（第 1 名），另外三题仍排第 1。该结果只代表这组教学样本。

### 任务 03：带引用的生成（离线契约）

`task_03_grounded_answer.answer_question()` 接收检索函数 `search` 和生成函数 `generate`。检索到的 chunk 在本次请求里编号为 `S1`、`S2` 等，模型只需要返回答案和编号，程序再把编号映射回文件名和原始行号。没有检索结果时直接弃答；模型也可以在资料不足时主动弃答。不存在的引用或无引用的答案会被拒绝。

目前用真实词法检索和模拟生成响应验证流程，未接入真实生成服务。引用校验只能验证来源在本次上下文中，不能证明该来源支持答案。

### 任务 04：端到端问答

把任务 02 的本地 BGE 索引和真实生成函数传给任务 03。Phase 03 使用自己的同步 HTTP 适配器，不需要安装 Phase 02。提问和命中的片段会发给 `LLM_BASE_URL` 指定的服务（须支持 `POST /responses`，可能计费）。沿用 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`，不需要价格变量。适配器只发送一次请求，不自动重试。

在 `phase-03-rag` 下安装本阶段依赖和本地推理组件：

```bash
.venv/bin/python -m pip install -e '.[dev,local]'
```

然后运行（离线模式要求权重已缓存于该目录）：

```bash
HF_HOME="$PWD/.venv/hf-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m ai_engineering_phase_03.task_04_live_rag \
  --corpus datasets/corpus --question '忘了口令怎么办？'
```

输出包含 `answer` 和 `sources`（文件、行号、片段原文）。`HF_HUB_OFFLINE` 只限制模型权重下载，不会禁止生成 API 请求。当前未设置相似度阈值，低相关查询也可能返回候选；资料不足时仍需模型弃答，引用校验不能保证忠实度。

### 任务 05：回答与弃答评测

使用 `datasets/answers_v1.json` 对 3 道有证据题和 2 道无答案题跑同一套 RAG。整轮复用本地文档索引；报告分别列出通过、未通过、调用或解析错误，不把错误当成正确弃答。关键词和必需证据行是教学基线，不等同语义正确或忠实度评估；例如同义改写也可能导致关键词检查失败。

```bash
HF_HOME="$PWD/.venv/hf-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m ai_engineering_phase_03.task_05_answer_evaluation \
  --corpus datasets/corpus --dataset datasets/answers_v1.json --k 3 \
  > answers-baseline.json
```

命令复用任务 04 的 `LLM_*` 配置，每题最多发起一次请求，共最多 5 次。进度走 stderr，JSON 走 stdout；`answers-baseline.json` 是本次运行的报告，仓库留档报告记录了真实运行：自动评分 4/5，无调用错误；人工复核 5/5，唯一的自动未通过是「重置密码」被改写为「忘记密码时，可通过注册邮箱重置」。

### 任务 06：混合检索与 RRF

教学目标：在同一语料、题集和评分规则下，对比词法、语义和混合检索，区分「找回原本漏掉的证据」和「把已经找到的证据排得更靠前」。不要求混合方案胜出。

词法与语义各取最多 `--candidate-k` 个片段，再用倒数排名融合（RRF）：每路第 `r` 名贡献 `1 / (60 + r)`，同一个片段同时命中两路时分数相加，最后取 `--k` 个。不直接相加字面分和余弦分，也不把同一个文件里的不同证据行合并。

```bash
HF_HOME="$PWD/.venv/hf-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m ai_engineering_phase_03.task_06_hybrid \
  --corpus datasets/corpus --dataset datasets/retrieval_v1.json --k 3 --candidate-k 3
```

本地 BGE 实跑结果（同一组 4 题）：词法 Recall@3 / MRR@3 为 0.75 / 0.75，语义与混合均为 1.00 / 1.00，逐题排序也相同。混合在这组语料没有超过语义基线。该实验不调用生成 API，也不替换任务 04–05 的默认检索器。

**任务 06 教学验收完成。** 这四题仅用于验证三路检索和 RRF 流程，不用于判断哪种方案更适合生产。词法是教学版字面匹配，不是 BM25；当前保留纯语义作为默认检索方式。

### 任务 07：候选重排（离线契约）

RRF 看已有榜单上的名次；重排器拿到首阶段候选后，用 `(问题, 片段原文)` 重新打分。`task_07_reranking.rerank()` 接收候选和批量评分函数 `score_pairs`，按新分数取前 `k` 个，平分保留原顺序。它不会扩大候选范围，也不会改变引用位置。

```bash
.venv/bin/python -m pytest -q tests/test_task_07_reranking.py
```

测试用固定分数展示两种情况：正确证据在候选里，可以升到第 1；正确证据没进候选，无论分数多高都找不回来。当前没有接真实重排模型，也不修改默认检索器；测试不代表真实相关性或延迟收益。

### 任务 08：切片持久化与同步

`task_08_chunk_store.sync_corpus()` 先读取完整语料，再按 `(文件名, 行号)` 对账：新增的行插入，改过的行更新，已删除的行移除，没变的行不重写。`load_chunks()` 读取持久化片段，可直接交给现有词法检索。数据库连接由调用方创建和关闭；同步应使用没有打开事务的连接，并且一个数据库只对应一份语料目录。

```bash
.venv/bin/python -m pytest -q tests/test_task_08_chunk_store.py
```

测试验证重复同步不重写、关闭连接后数据仍在、旧内容不再被检索到，以及错误目录不会清空数据。这一步只保存原文和来源，不保存向量；仍会扫描整个目录比较差异，也没有改动现有问答入口。

### 任务 09：按来源做 ACL 检索过滤

ACL 在检索候选生成阶段生效。调用方根据已认证身份提供 `allowed_sources`，`authorized_search()` 只返回允许来源；模型既看不到禁止片段，也无法引用它们。用户问题本身不提供权限信息。当前用内存词法检索展示过滤顺序，后端返回全量排序后再过滤；生产数据库应把 ACL 条件下推到查询层，避免扫描和泄漏候选给应用层。

```bash
.venv/bin/python -m pytest -q tests/test_task_09_acl_retrieval.py
```

`datasets/acl_v1.json` 覆盖普通账号问题、授权 HR 私有文档，以及普通用户询问 HR 内容。评测同时看期望来源是否可达和禁止来源是否泄漏。这个离线任务只验证来源级隔离，未实现身份认证，也不代表数据库或线上权限已部署。

### 任务 10：SQLite 向量持久化

任务 08 只存 chunk 文本；任务 10 再存每条 chunk 对应的 Embedding 向量。首次同步时批量编码全部片段，后续只给新增或文本变化的片段编码；删除片段时同步删除对应向量。新连接可从 SQLite 恢复原文和向量，不必重建文档向量。查询仍由同一个 BGE 编码后，对 SQLite 读出的向量做内存精确扫描。

```bash
.venv/bin/python -m pytest -q tests/test_task_10_vector_store.py
```

测试用可预测的假向量验证首次建索引、关闭并重开连接、无变化不重复编码、更新只编码变化行、删除清除向量。当前是教学用 SQLite 精确扫描，没有 ANN、并发服务、向量模型版本管理或 query CLI，也没有宣称达到生产规模。

### 任务 11：检索与延迟评测报告

Task 05 测最终回答；Task 11 单独测检索阶段有没有取回标注的证据行，并记录检索耗时。两道无答案题不参与证据召回，因为它们没有标注证据；弃答仍由 Task 05 检查。这里的 P95 只覆盖本地查询向量化与内存排序，不含模型加载、文档建索引、生成 API 或端到端延迟。

```bash
HF_HOME="$PWD/.venv/hf-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m ai_engineering_phase_03.task_11_retrieval_evaluation \
  --corpus datasets/corpus --dataset datasets/answers_v1.json --k 3 \
  > reports/retrieval-evaluation-v1.json
```

[本地实跑报告](reports/retrieval-evaluation-v1.json)包含每题命中行与延迟。该数据只有 3 道可回答题，P95 使用 nearest-rank 定义，等于这三次中的最大值；报告是教学样例，不用于服务 SLO 或生产性能判断。未调用生成模型，成本为 0。

### 任务 12：查询改写与多查询融合

查询改写把用户问题映射为一个或多个保留原意的检索表达，再合并各路结果。这里用固定术语别名做离线教学（如「口令 → 密码」），原问题始终保留；各查询分别走 BGE，再以 RRF 合并。它不是 LLM 改写，也不代表别名覆盖充分。

```bash
HF_HOME="$PWD/.venv/hf-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m ai_engineering_phase_03.task_12_query_rewrite \
  --corpus datasets/corpus --dataset datasets/answers_v1.json --k 3 \
  > reports/query-rewrite-v1.json
```

[实跑报告](reports/query-rewrite-v1.json)：原始检索和规则改写后的证据 Recall@3、MRR@3 均为 1.00；3 道可回答题已经全命中，所以没有可见质量提升。改写查询 P95 为 5.85 ms，原始查询为 4.86 ms；样本仅 3 题且计时波动大，不能据此推断性能差异。没有调用生成 API。该结果只演示流程，不作为启用改写的依据。

### 任务 13：纯文本切片与来源偏移

现有语料按行切片，适合小例子，但长行可能超过模型上下文预算。Task 13 的 `ingest_text_files()` 独立读每个 UTF-8 文本文件，再由 `chunk_text()` 按最大字符数切分，尽量靠近句末或空白，并支持重叠。每个 `TextChunk` 保留文件名、原文字符起点和片段文本；它不复用 Task 01 的按行 `Chunk`，避免把字符偏移误当行号。

```bash
.venv/bin/python -m pytest -q tests/test_task_13_ingestion.py
```

测试覆盖预算限制、重叠切片、超长无标点文本、空文件、偏移可定位和文件间隔离。字符数是教学用预算，不等于 token 数；这一步只处理纯文本，不解析 PDF、HTML 或 Office 文档，也尚未接入向量持久化和生成引用。

### 任务 14：固定窗口与递归分隔符切片

Task 13 每次看一个固定字符窗口，再在窗口后半段找边界。Task 14 的 `recursive_chunk_text()` 则按分隔符优先级递归：先段落/换行，再句末，再空白，最后才硬切。得到较短片段后会尽量合并到 `max_chars` 预算；重叠从前块尾部复制，若会超过预算就缩小实际重叠。`start_char` 仍指向原文，便于定位。

```bash
.venv/bin/python -m pytest -q tests/test_task_14_recursive_chunking.py
```

测试覆盖优先分隔、递归硬切、字符上限和原文偏移。本任务验证切片机制，不声称递归法能提高检索指标；要判断效果，还需用同一个检索评测集分别建立两种切片的索引，并比较证据召回、排名和成本。

### 任务 15：固定窗口与递归切片的检索对照

`task_15_chunking_evaluation` 用同一原文、问题、字符预算和 BGE，分别切片建索引。每题从原文定位一段证据；只有一个 Top K 片段完整覆盖这个范围，才算命中。`evidence_in_index` 为 `false` 表示没有任何单块包含完整证据，为 `true` 但排名为 `null` 则表示证据存在、只是没进 Top K。

```bash
HF_HOME="$PWD/.venv/hf-cache" HF_HUB_OFFLINE=1 \
  .venv/bin/python -m ai_engineering_phase_03.task_15_chunking_evaluation \
  --corpus datasets/chunking_corpus --dataset datasets/chunking_v1.json \
  --max-chars 50 --overlap-chars 8 --k 3
```

[本地实跑报告](reports/chunking-v1.json)比较完整证据 Recall@K、MRR@K、片段数和索引字符数（重叠部分重复计入）。这里只看单块覆盖，不评估多个片段拼起来能否回答。两题仅用于跑通流程，不用于判断哪种切片更好。没有调用生成模型，也没有改动现有问答入口。

### 任务 16：按 Markdown 标题切片

`task_16_markdown_chunking.chunk_markdown()` 先识别 `#` 到 `######` 的标题及层级，再用 Task 14 对每个章节的正文独立切片。短正文直接保留；长正文允许章节内部重叠，但 overlap 不跨标题。围栏代码块内的 `#` 不视作标题。每个片段保留 `headings`（例如 `("账号管理", "密码重置")`）、`source` 和原文 `start_char`。标题作为元数据单独存放，不拼进正文，以便直接用偏移取回原文。

```bash
.venv/bin/python -m pytest -q tests/test_task_16_markdown_chunking.py
```

这是轻量的标题识别器，不是完整 Markdown 解析器：不识别下划线式标题或嵌套容器，长代码块仍可能被分割。本任务只验证切片和定位；Task 17 单独接入语义检索。

### 任务 17：用 Markdown 标题路径补充检索上下文

先用 Task 16 的 `chunk_markdown()` 得到正文及标题路径，再由 `MarkdownIndex.build()` 把 `账号 > 密码重置` 和正文一起送去向量化。查询复用 Task 02 的余弦排序，拿到结果后按内部编号还原为原始 `MarkdownChunk`，因此标题路径和正文仍然分开，`start_char` 仍能定位到原文。

```bash
.venv/bin/python -m pytest -q tests/test_task_17_markdown_retrieval.py
```

测试用固定向量验证：即使两个片段正文相同，建索引的输入仍包含各自的标题；检索返回的是原文，而不是拼接后的文本。这里没有测量真实 BGE 的检索收益，也没有改动 Task 04 问答入口或向量持久化。

### 任务 18：Markdown 问答与原文引用

`answer_markdown_question()` 接收 Task 17 的 `index.search` 和调用方提供的 `generate`。检索结果的标题路径和正文一起交给 Task 03；Task 03 分配 `S1`、`S2` 等临时引用编号，负责解析回答、处理弃答和拒绝未知引用。Task 18 再将通过校验的引用还原为包含文件名、标题路径和字符偏移的原始 `MarkdownChunk`。命中候选为空时不调用生成；有候选但资料不足时，模型可以按约定弃答。引用编号校验不等于判断回答是否忠实于原文。

```bash
.venv/bin/python -m pytest -q tests/test_task_18_markdown_answer.py
```

测试使用固定向量和模拟生成，覆盖有效引用、空检索、模型主动弃答和无效引用。本任务是可调用的问答入口，不改变 Task 04 的纯文本 CLI，也没有实跑 Markdown 生成 API。

## 学习版收尾

Task 01–18 覆盖原生 RAG 的检索、生成、弃答和引用闭环，以及离线持久化、按来源过滤、评测和 Markdown 切片。纯文本链路可按 Task 04 的命令实跑；Markdown 链路暂用 Task 18 的离线测试复现。

```bash
# 在 phase-03-rag 目录执行，沿用已配置好的 .venv
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/mypy
```

已有报告：[纯文本回答](answers-baseline.json)、[证据检索](reports/retrieval-evaluation-v1.json)、[查询改写](reports/query-rewrite-v1.json)、[切片对照](reports/chunking-v1.json)。小数据集用于复现流程和排查失败，不用于判断策略优劣或生产性能。

留待后续：向量数据库迁移、框架等价重构、多轮检索、统一的引用与忠实度评测，以及服务化。本次按学习版收尾，不视为已满足下方完整路线图的验收标准。

## 完整路线图验收标准

- 索引幂等，chunk 可追溯，删除和更新能正确传播。
- 回答引用可定位到原文，越权文档不能进入检索候选。
- 自动报告 Recall@K、MRR、引用正确率、忠实度、P95 和成本，并有人审抽检。
- 每项高级策略都有相对 baseline 的收益与代价，不因技术流行而默认启用。

**交付物：** RAG 服务、版本化评测集、消融报告、失败案例和优化复盘。详见 [总路线图](../ROADMAP.md)。
