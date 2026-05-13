---
type: research
created: 2026-05-13
updated: 2026-05-13
status: draft-for-implementation
scope: long-session agent memory graph construction
sources_reviewed: 40
---

# 长 session Agent Memory Graph 构造逻辑调研

> 目标：评估一种「按时间切片 → 当日内部 topic tree 化 → topic 间建边 → topic 递归展开 → high-level topic 与历史 high-level topic 建关联」的 memory graph 构造方式，判断它是否能让 coding/research agent 在长 session 下更高效、更准确、花费更少地利用 memory 并完成目标。

## 0. 结论摘要

我认为这个方向是成立的，但需要做三点修正，才能从“看起来很像知识图谱”变成真正省 token、低延迟、可验证的 agent memory 系统：

1. **顶层不应只有“日期”，而应是 `time × task/session` 双索引。**
   - 每天一个 session/day index 很适合作为最上层导航，便于压缩、归档和人工审计。
   - 但 agent 做任务时更常按 issue、branch、目标、文件模块、决策链检索；所以顶层建议保留 `day_id`，同时为 `task_id / repo / branch / goal / agent_role` 建 secondary index。

2. **内部 topic tree 化非常有价值，但不要把所有 topic 两两建边。**
   - 完整 pairwise edge 是 `O(n²)`，topic 数多时成本和噪声会迅速上升。
   - 更好的方式：先用 embedding / entity overlap / artifact overlap 生成候选边，再用 LLM 只验证 top-K 候选；对低置信边延迟生成。

3. **graph 的核心价值不是“多存关系”，而是“逐级展开 + 只把必要上下文带回 prompt”。**
   - 顶层 day/topic summary 应该极短，常驻或高频可见。
   - topic 下的 subtopic、decision、artifact、raw evidence 只在查询命中时展开。
   - 所有 LLM 生成的节点/边必须能追溯到 raw session span，否则长 session 后会累积错误 memory。

推荐实现形态可以称为 **Temporal Hierarchical Topic Graph（THTG）**：

```mermaid
flowchart TD
  Raw[Raw session events / turns / tool outputs] --> Day[DaySession node]
  Day --> T1[Topic node: goal/decision/workstream]
  Day --> T2[Topic node]
  T1 --> ST11[Subtopic]
  T1 --> ST12[Decision / Artifact / Blocker]
  ST11 --> Leaf[Evidence leaf: message span / file / command]
  T1 -. candidate verified edge .-> T2
  T1 -. cross-day edge .-> OldTopic[Historical high-level topic]
  OldTopic --> OldEvidence[Older evidence leaves]
```

这套结构与外部项目的关系：

- **RAPTOR** 证明了“递归摘要树”能解决长文本只取小 chunk 时缺少全局上下文的问题。
- **PageIndex** 证明了“结构索引 + LLM reasoning tree search + 精确 evidence fetch”可以在不依赖向量库的情况下处理长文档；这直接支持 THTG 的 tree-first 检索路径。
- **Microsoft GraphRAG** 证明了“知识图谱 + 层级 community summaries”适合全局问题和跨片段综合。
- **Graphiti/Zep** 证明了 agent memory 需要 temporal validity、provenance 和增量更新，而不是静态 KG。
- **agentmemory** 证明 coding-agent memory 需要 hook-level capture、multi-tier consolidation、hybrid retrieval、temporal graph、token-budgeted context injection，而不是只靠人工维护 MEMORY.md。
- **A-MEM** 证明了 linked-note / Zettelkasten 式动态 memory linking 适合 agent 经验复用。
- **Mem0** 给出生产化提醒：长程记忆必须选择性抽取、混合检索、控制延迟和 token；完整图关系并不总是必要。
- **LangMem/LangGraph** 给出 memory 类型 taxonomy：semantic / episodic / procedural 不应混在同一节点语义里。
- **Letta/MemGPT** 给出 context budget 经验：只有小而稳定的核心 memory 应常驻 prompt；大规模历史应工具化检索。
- **LightRAG** 给出轻量 graph-RAG 经验：去重、增量更新和 local/global 双层检索是控成本关键。

---

## 1. 用户提出的 memory graph 构造逻辑复述

用户设想的构造流程：

1. **按时间做 session 切片**：例如每天完成一个 session 构造，作为最高层 index。
2. **当日内部 tree 化**：LLM 将当日所有讨论内容总结为若干相对独立的 topic 节点。
3. **topic 间建边**：如果 topic 之间存在任意联系，就两两构造边并赋予边属性。
4. **topic 递归构造**：对每个 topic 内部再用类似方式做子 topic / 子树 / 边。
5. **历史关联**：对最高层节点，与历史最高层节点构造关联性。

这相当于把 long session memory 从“线性聊天记录”变成：

- 时间分片的索引层；
- 每个时间片内部的层级主题树；
- 每层主题之间的 typed relation graph；
- 跨时间的 high-level topic graph。

这个方向的关键优点是：

- **压缩成本**：agent 不需要把整段 session history 塞回 prompt。
- **召回路径明确**：先找 day/topic，再逐级下钻。
- **跨 session 连续性**：通过 high-level topic cross-link 复用历史工作。
- **人工审计友好**：按天、topic、证据叶子回溯。

关键风险是：

- summary 可能丢失细节；
- 边可能被 LLM 幻觉生成；
- pairwise relation 过密导致 graph hairball；
- 日期切片可能切断真实任务边界；
- 维护成本可能吞掉节省的 token。

---

## 2. 外部项目详析

### 2.1 Graphiti / Zep：temporal context graph for agent memory

**参考来源**

- Graphiti GitHub README: https://github.com/getzep/graphiti
- Zep paper: https://arxiv.org/abs/2501.13956
- Graphiti blog: https://blog.getzep.com/graphiti-knowledge-graphs-for-agents/

**核心定位**

Graphiti 是 Zep 的开源 temporal context graph engine，用于为 agent 构造可查询、可增量更新、带时间语义的上下文图。它强调：事实会随时间变化；agent memory 不能只存静态 triplet 或 flat chunks；每个 derived fact 应能追溯到原始 episode。

**架构要点**

1. **Episode / provenance 层**
   - 原始对话、文档、结构化数据进入系统时作为 episode 保存。
   - 所有实体、关系、事实都能追溯回 episode。
   - 这对 long session agent 很重要：summary 出错时必须能回到原文。

2. **Entity node**
   - 人、项目、文件、概念、策略、产品等被抽取成实体节点。
   - 节点 summary 会随新信息演化。
   - 对 coding agent，可将 repo、branch、issue、file、test、decision、blocker 都当作实体。

3. **Fact / relationship edge**
   - 边表达实体间关系。
   - Graphiti 强调 fact 有 temporal validity window：何时开始成立、何时被替代或失效。
   - 这对应 long session 中非常常见的问题：旧结论被新测试结果推翻、旧分支被 force update、旧 plan 被用户改写。

4. **Ontology**
   - 支持 prescribed ontology，也支持 learned ontology。
   - 对你的 memory graph，建议混合使用：核心边类型固定，topic 内实体类型可由 LLM 扩展。

5. **Retrieval**
   - 结合 semantic search、keyword search、graph traversal、temporal filters。
   - 这比单纯 vector search 更适合查询“某个决策为何变化”“哪个旧 blocker 已被解决”。

**与用户方案的对比**

| 维度 | 用户方案 | Graphiti/Zep |
|---|---|---|
| 顶层切片 | day/session | episode stream + temporal graph |
| 主要节点 | topic/subtopic | entity/fact/episode |
| 边语义 | topic 之间任意关系 | fact relationship，带时间有效期 |
| 递归层级 | topic 内继续 tree 化 | 不是主打摘要树，更偏 temporal KG |
| 历史关联 | high-level topic cross-link | 原生支持 temporal continuity/provenance |
| 核心启发 | 适合 human-readable session memory | 适合 machine-queryable evolving facts |

**可借鉴点**

- 给每条边加 `valid_from / valid_to / observed_at / superseded_by`。
- 每个 LLM 生成节点必须有 `source_spans`。
- 不把“topic 边”当最终事实；topic 边可以是导航边，事实边应落到 entity/decision/artifact 层。
- 跨日关联不要只做相似度；要检测旧记忆是否仍然有效。

**局限**

- Graphiti 更偏实体事实图，不直接解决“长 session topic tree 摘要层级”。
- 如果直接照搬，可能会把 coding agent 的过程性记忆拆成过细实体，降低可读性。
- 自建 Graphiti 风格系统需要图数据库、抽取 prompt、时间冲突逻辑和检索策略，复杂度不低。

**对本设计的结论**

Graphiti/Zep 是最接近“agent memory graph”的参考项目。你的方案应吸收它的 **temporal validity + provenance + incremental update**，但保留自己的 **day/topic tree** 作为更便宜的导航层。

---

### 2.2 Microsoft GraphRAG：hierarchical community graph + global/local query

**参考来源**

- Indexing overview: https://github.com/microsoft/graphrag/blob/main/docs/index/overview.md
- Query overview: https://microsoft.github.io/graphrag/query/overview/
- Dynamic community selection blog: https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/

**核心定位**

Microsoft GraphRAG 将非结构化文本变成知识图谱，并通过 community detection 生成多层级 community reports。它主要服务于 document corpus 上的 RAG，但它的分层索引方式与用户提出的“当日内容 topic tree 化 + high-level 历史关联”高度相似。

**架构要点**

1. **Indexing pipeline**
   - raw text 被切成 text units。
   - LLM 抽取 entities、relationships、claims。
   - 对 entity graph 做 community detection。
   - 为不同粒度的 community 生成 summaries / reports。
   - 结果通常存为 Parquet tables，embedding 写入 vector store。

2. **层级 community summaries**
   - 高层 community report 表示全局主题。
   - 低层 community report 更贴近具体证据。
   - 这和用户的 day → topic → subtopic → evidence tree 很像。

3. **Query modes**
   - Local Search：面向具体实体问题，结合 KG 和 raw text chunks。
   - Global Search：面向全局/摘要类问题，对 community reports 做 map-reduce。
   - DRIFT Search：从 local search 出发，引入 community information 扩大检索起点。

**与用户方案的对比**

| 维度 | 用户方案 | GraphRAG |
|---|---|---|
| 上层索引 | 按天 session | corpus/community hierarchy |
| 中间节点 | LLM topic | graph community report |
| 边 | topic relation | entity relationship + community membership |
| 查询 | 预期逐级下钻 | local/global/DRIFT query modes |
| 更新 | 每日增量 | 原设计更偏 batch indexing |
| 证据 | 需要 raw turn span | raw text units + extracted claims |

**可借鉴点**

- 区分 **global memory query** 和 **local memory query**。
  - Global：如“这个月 agent 在项目上遇到的主要 blocker 是什么？”
  - Local：如“上次为什么认为 health check 失败不是代码回归？”
- 不必让每个 query 都遍历细节；先检索 high-level topic/community summary，再决定是否下钻。
- 对 high-level topic 做动态筛选，避免每次 map-reduce 所有历史摘要。

**局限**

- GraphRAG 面向相对静态文档库；agent session memory 是持续写入、冲突频繁、目标变化快。
- GraphRAG 的构建成本较高，不适合每个小 turn 都重建。
- 社区检测不一定等价于 agent 任务 topic：一个 issue 的关键过程可能跨多个 entity community。

**对本设计的结论**

GraphRAG 是用户方案中“tree 化”和“历史 high-level 节点关联”的强参考。建议采用它的 **multi-level reports + local/global query** 思想，但将 batch graph build 改为 daily/idle-time incremental build。

---

### 2.3 RAPTOR：recursive abstractive tree for retrieval

**参考来源**

- Paper: https://arxiv.org/abs/2401.18059
- OpenReview PDF: https://openreview.net/pdf?id=GN921JHCRw
- Code reference: https://github.com/parthsarthi03/raptor

**核心定位**

RAPTOR 的核心是把长文本切块、embedding、聚类、摘要，然后递归构造多层摘要树；查询时可以在不同抽象层级取回上下文。它不强调 graph edge 或 temporal memory，但它非常接近用户方案中的“对每个 topic 继续使用相同方式进行构造”。

**架构要点**

1. **Bottom-up construction**
   - 底层是短文本 chunks。
   - 相似 chunks 聚类。
   - 每个 cluster 被摘要成父节点。
   - 父节点继续 embedding / clustering / summarization，直到形成树根或少量高层节点。

2. **Multi-level retrieval**
   - 查询可以命中底层细节，也可以命中高层摘要。
   - 对需要整体理解的任务，直接检索顶层摘要更省 token。
   - 对需要证据的任务，下钻到底层 chunks。

3. **Collapsed tree vs traversal**
   - Collapsed retrieval：把所有层级节点放入同一检索空间。
   - Tree traversal：先命中高层，再沿树下钻。

**与用户方案的对比**

| 维度 | 用户方案 | RAPTOR |
|---|---|---|
| 输入 | session turns / discussions | documents / chunks |
| 内部结构 | topic tree + edges | recursive summary tree |
| 边语义 | topic 关系边 | parent/child tree edge |
| 历史关联 | high-level cross-day links | 不主打跨 corpus temporal linking |
| 检索 | 预期 topic route | multi-level summary retrieval |

**可借鉴点**

- 递归 tree 化应该有明确停止条件：节点 token 数、topic 独立性、查询频率、证据密度。
- 父节点 summary 不应替代子节点原文；它只是导航和压缩层。
- 所有层级节点都可 embedding，以支持“直接命中某一抽象层级”。

**局限**

- 没有原生 typed edge、temporal validity、conflict resolution。
- 纯摘要树对“这个结论被哪次测试推翻”这类问题不够强。
- 聚类式 tree 对会话中的 task boundary 不一定准确；需要结合 issue/goal/file metadata。

**对本设计的结论**

RAPTOR 是用户方案内部 tree 化的最佳算法参照。建议把 day 内 topic tree 的构建看作 RAPTOR-like，但在每个 tree node 上额外挂 `source_spans`、typed metadata 和 optional graph edges。

---

### 2.4 A-MEM：Zettelkasten-inspired agentic memory network

**参考来源**

- A-MEM GitHub: https://github.com/agiresearch/A-mem
- A-MEM paper: https://arxiv.org/abs/2502.12110
- Evaluation code: https://github.com/WujiangXu/AgenticMemory

**核心定位**

A-MEM 将 Zettelkasten 的 linked notes 思想用于 LLM agent memory。它不只是存 memory，而是让 agent 动态生成带结构属性的 note，并把新 note 与历史 note 建立链接，使 memory network 随使用演化。

**架构要点**

1. **Atomic memory note**
   - 每个 memory note 应尽量表达一个自包含单元。
   - note 有 content、context、keywords、tags、category、timestamp 等结构属性。

2. **Semantic indexing**
   - 使用 ChromaDB 做向量索引。
   - 新 memory 进入时，先通过语义搜索找相关历史 memory。

3. **Linking and evolution**
   - 新 note 会分析历史相似 memory。
   - 系统建立 meaningful links。
   - 相关 memory 的 metadata/context/tags 可能被更新。

4. **Agent-driven decisions**
   - memory 组织不是固定规则；LLM/agent 参与决定如何组织、链接、演化。

**与用户方案的对比**

| 维度 | 用户方案 | A-MEM |
|---|---|---|
| 基本单元 | topic/subtopic | atomic memory note |
| 内部组织 | tree + topic edge | linked-note network |
| 历史关联 | high-level topic cross-link | 新 note 自动链接历史 notes |
| 时间 | day/session 切片 | note timestamp，但 temporal validity 不突出 |
| 目标 | 高效长 session 检索 | agent experience reuse |

**可借鉴点**

- topic 内不要只存摘要；应拆出 atomic notes：decision、lesson、blocker、artifact、preference、rule。
- edge 可以借鉴 Zettelkasten：`supports`、`contrasts`、`extends`、`reuses`、`supersedes`、`same_problem`。
- 新 topic 与历史 topic 的 cross-link 可以先从 note-level candidate links 聚合出来，而不是直接让 LLM 比较所有 high-level topic。

**局限**

- 纯 linked-note network 容易变成“很多相关但无层次”的网，检索路径不如 day/topic tree 清晰。
- 如果让 agent 过度自由组织 memory，会出现标签漂移、重复 note、边语义不稳定。
- 对 coding agent 来说，artifact-level evidence（commit、file、test output）必须比 note 文本更强。

**对本设计的结论**

A-MEM 是 topic edge / memory evolution 的重要参考。建议在 topic tree 的叶子层加入 A-MEM-like atomic memory notes，但用固定 schema 和 provenance 限制自由度。

---

### 2.5 Mem0：production memory layer and graph/entity recall tradeoff

**参考来源**

- Platform overview: https://docs.mem0.ai/platform/overview
- OSS v2 → v3 migration: https://docs.mem0.ai/migration/oss-v2-to-v3
- Mem0 paper: https://arxiv.org/abs/2504.19413
- Mem0 GitHub: https://github.com/mem0ai/mem0

**核心定位**

Mem0 是面向生产 agent 的 managed / OSS memory layer，目标是让 agent 跨 session 保持个性化和连续性，同时显著降低 latency 和 token cost。它曾强调 graph memory；较新的 OSS v3 迁移文档显示，自托管算法转向 ADD-only extraction、hybrid search、entity linking，并移除旧 graph store 配置。

**架构要点**

1. **Memory add/search/update/delete API**
   - 面向 user、agent、session 等作用域。
   - 应用方不直接维护 prompt 里的所有历史，而是把 memory 写入外部 memory layer。

2. **Selective extraction**
   - 从会话中动态抽取值得记住的信息。
   - paper 强调 persistent memory 对多 session dialogue coherence 的价值。

3. **Hybrid retrieval**
   - 新算法使用 semantic + BM25 keyword + entity matching。
   - Entity linking 在 vector store 中维护 parallel entity collection，用于 boost relevant memories。

4. **Graph memory 的生产折中**
   - Platform 仍提供 graph memory / graph services。
   - OSS v3 迁移移除了旧 `enable_graph` / `graph_store` 配置，改用 entity linking 方式增强召回。
   - 这说明完整图数据库对许多生产场景可能太重；轻量 entity boosting 足以覆盖一部分需求。

5. **评估导向**
   - Mem0 paper 以 LoCoMo 等 long-term conversation benchmark 评估，并报告 latency/token cost 优势。
   - 对我们的设计，这意味着不能只看 recall，还要看 p95 latency 和 token saved。

**与用户方案的对比**

| 维度 | 用户方案 | Mem0 |
|---|---|---|
| 结构 | time/topic tree + graph | API memory layer + hybrid search/entity linking |
| 写入 | daily/session build | per interaction add/extract |
| 关系 | topic/topic and recursive edge | graph memory 或 entity linking boost |
| 检索 | hierarchical graph traversal | search API + reranking/boosting |
| 生产重点 | 设计中未明确 | latency、token cost、managed infra、eval |

**可借鉴点**

- 从一开始就记录 `token_saved_estimate`、`retrieval_latency_ms`、`hit_rate`。
- 不一定第一版就上完整 graph DB；可以先做 entity/topic linking + vector/BM25 混合检索。
- 写入时区分 `ADD-only raw memories` 与 `derived current-state profile`，避免旧事实被物理删除导致审计断裂。

**局限**

- Mem0 更像通用 memory API，不直接提供用户方案中“day tree + recursive topic graph”的可读结构。
- ADD-only 对快速变化的 coding 状态可能带来旧事实干扰，必须在检索排序中处理 freshness 和 supersession。
- Graph memory 能力在 Platform / OSS 之间存在差异，实现时不能只看旧示例。

**对本设计的结论**

Mem0 给出的最大启发是：memory graph 的成功指标必须包含 **准确率、延迟、token 成本、工程维护成本**。用户方案应避免“一开始构造完整知识图谱”的冲动，先实现能证明省钱且不降质的最小闭环。

---

### 2.6 LangMem / LangGraph：memory taxonomy, hot path vs background formation

**参考来源**

- LangMem GitHub: https://github.com/langchain-ai/langmem
- LangMem concepts: https://langchain-ai.github.io/langmem/concepts/conceptual_guide/
- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence

**核心定位**

LangMem 是 LangChain/LangGraph 生态里的 long-term memory 工具集。它提供 memory manager、manage/search memory tools、background manager、prompt optimizer，并与 LangGraph long-term store 集成。它对 memory graph 的最大价值不是图算法，而是 memory 类型和写入时机的 taxonomy。

**架构要点**

1. **Memory types**
   - Semantic memory：事实、知识、偏好、关系。
   - Episodic memory：过去经验、完整场景、做法和结果。
   - Procedural memory：系统行为、prompt 规则、风格和工作方法。

2. **Profiles vs collections**
   - Profile：当前状态，适合覆盖更新，如用户偏好、当前项目约束。
   - Collection：多条记录，适合上下文检索，如历史经验、事件、决策。

3. **Writing memories**
   - Conscious / hot path：对话中立即写 memory，延迟高但及时。
   - Subconscious / background：交互后反思提取，延迟不影响前台，适合高召回总结。

4. **Storage namespaces**
   - 支持按 organization/user/application/context 组织 memory。
   - 这与用户方案的 day/topic index 可以组合成 namespace schema。

5. **LangGraph persistence**
   - Checkpointer 保留 thread-level state。
   - Store 负责跨 thread 的 long-term memory。
   - 对长 running thread，完整 state checkpoint 可能增长，需要 delta/trim/compaction 策略。

**与用户方案的对比**

| 维度 | 用户方案 | LangMem/LangGraph |
|---|---|---|
| 结构 | 时间/topic graph | typed long-term memory + namespace store |
| 写入时机 | daily/session summarization | hot path + background formation |
| memory 类型 | 未显式分类 | semantic / episodic / procedural |
| 检索 | graph traversal | direct / semantic / metadata filtering |
| 成本控制 | 通过层级摘要 | 通过 formation timing 和 store retrieval |

**可借鉴点**

- topic 节点不要只叫 topic，应标注 memory kind：semantic / episodic / procedural / artifact / decision / blocker。
- daily build 应属于 background formation；critical user instruction / constraint 可以 hot path 写入。
- namespace 建议：`(repo, branch_or_issue, date, memory_kind)`，另建全局 `procedural` namespace 存跨项目教训。

**局限**

- LangMem 不直接解决 graph edge schema、cross-day topic linking、temporal invalidation。
- 如果只使用 semantic store，容易恢复成“向量库 + 记录”，缺少用户想要的 graph navigation。

**对本设计的结论**

LangMem/LangGraph 是 implementation model 的好参考：memory graph 可以作为 higher-level store 之上的结构化索引，而不是替代短期 checkpoint / long-term store。

---

### 2.7 Letta / MemGPT：memory hierarchy and context window governance

**参考来源**

- Memory blocks: https://docs.letta.com/guides/core-concepts/memory/memory-blocks/
- Archival memory: https://docs.letta.com/guides/core-concepts/memory/archival-memory/
- Context hierarchy: https://docs.letta.com/guides/core-concepts/memory/context-hierarchy
- MemGPT architecture page: https://docs.letta.com/guides/agents/architectures/memgpt

**核心定位**

Letta 延续 MemGPT 的 memory hierarchy：一部分 memory 始终在 context window 中，另一部分 memory 在外部存储中按需检索。它强调 agent 是 stateful 的，memory blocks 是可持久化、可被 agent 更新、也可跨 agent 分享的 context management primitive。

**架构要点**

1. **Memory blocks / core memory**
   - Memory block 是 agent context window 中持久可见的结构化块。
   - 每个 block 有 label、description、value、limit。
   - 可读写，也可设为 read-only。
   - 适合 persona、human/user、current constraints、tool guidelines、scratchpad。

2. **Archival memory**
   - 通用 semantic vector DB。
   - 不能 pin 到 context，需要 agent 通过工具按需搜索。
   - 适合 conversation logs、docs、technical references、research notes、historical records。

3. **Conversation search vs archival memory**
   - Conversation search 用于找过去原话。
   - Archival memory 用于 agent 选择性长期保存的 facts/knowledge/reference。

4. **Context hierarchy**
   - 不同 context source 有优先级。
   - 对 agent memory graph 设计来说，核心问题不是“都存哪”，而是“哪些内容应该常驻 prompt”。

**与用户方案的对比**

| 维度 | 用户方案 | Letta/MemGPT |
|---|---|---|
| 顶层结构 | day/topic graph | core memory + archival memory + recall/conversation search |
| 常驻内容 | 未明确 | memory blocks always visible |
| 细节检索 | topic tree 下钻 | tool-based archival search |
| 更新 | daily build | agent self-editing blocks + external archive |
| 成本控制 | 层级压缩 | context hierarchy |

**可借鉴点**

- 把最顶层 day/topic index 的“最近活跃摘要”放入 core memory / pinned memory；不要把整张 graph 常驻。
- `procedural lessons`、`active task constraints`、`current branch/issue state` 适合 block；历史详细讨论适合 archival/topic graph。
- graph retrieval 返回给 agent 的上下文应限制为：少量 high-level node + 必要 evidence leaves + freshness/status。

**局限**

- Letta 的 memory hierarchy 并不自动构造 topic graph。
- Memory block 如果让 agent 自由修改，可能产生 silent corruption；重要规则需要 read-only 或 human-reviewed。

**对本设计的结论**

Letta/MemGPT 是 context budget 治理的强参考。用户方案应明确：memory graph 是外部 archive/index，只有最少量的 active summaries 和 invariant rules 常驻 prompt。

---

### 2.8 LightRAG：lightweight graph-enhanced retrieval

**参考来源**

- Project site: https://lightrag.github.io/
- Paper: https://arxiv.org/abs/2410.05779
- GitHub: https://github.com/HKUDS/LightRAG

**核心定位**

LightRAG 将 graph structures 引入 text indexing 和 retrieval，强调比传统 flat chunks 更能处理跨 chunk 依赖，同时通过 lightweight design、deduplication 和 incremental update 控制成本。

**架构要点**

1. **Graph-based text indexing**
   - 从文本中构造实体/关系结构。
   - 通过图结构支持多跳信息理解。

2. **Dual-level retrieval**
   - 同时支持 low-level detail retrieval 和 high-level knowledge discovery。
   - 这对应用户方案里的 subtopic/evidence 与 high-level topic。

3. **Deduplication**
   - 合并不同片段中重复实体和关系，减少 graph operation overhead。
   - 对 long session memory 非常关键：同一个 issue、文件、决策会在多天重复出现。

4. **Incremental update**
   - 新数据能及时进入索引，而不是每次全量重建。

**与用户方案的对比**

| 维度 | 用户方案 | LightRAG |
|---|---|---|
| 结构 | day/topic recursive graph | graph-enhanced text index |
| 查询 | hierarchical topic route | local/global-ish dual-level retrieval |
| 更新 | daily build + history link | incremental update |
| 去重 | 未明确 | explicit dedup reduces overhead |
| 目标 | agent memory | RAG over changing documents |

**可借鉴点**

- 必须内建 dedup：same topic/entity/artifact detection 是长期成本控制关键。
- 高低层检索都要保留：高层省 token，低层保真。
- 对跨天链接先做 entity/topic dedup，再做 semantic relation。

**局限**

- LightRAG 更偏文档 RAG，不直接提供 agent procedural/episodic memory schema。
- Temporal validity、用户指令覆盖、任务状态机等需要另行设计。

**对本设计的结论**

LightRAG 是工程轻量化参考。它提醒我们：如果 memory graph 不能增量、不能去重、不能局部查询，就很难比普通 RAG 更省钱。

---

### 2.9 PageIndex：vectorless reasoning-based tree search for long documents

**参考来源**

- PageIndex GitHub README: https://github.com/VectifyAI/PageIndex
- PageIndex client implementation: https://github.com/VectifyAI/PageIndex/blob/main/pageindex/client.py
- PageIndex tree builder: https://github.com/VectifyAI/PageIndex/blob/main/pageindex/page_index.py
- PageIndex retrieval helpers: https://github.com/VectifyAI/PageIndex/blob/main/pageindex/retrieve.py
- Agentic vectorless RAG demo: https://github.com/VectifyAI/PageIndex/blob/main/examples/agentic_vectorless_rag_demo.py

**核心定位**

PageIndex 的定位不是 agent memory，而是 long-document RAG。它提出的关键点是：传统 vector RAG 依赖“相似度”，但专业文档问答需要“相关性”和多步推理；因此它不用向量库，而是先把 PDF/Markdown 转成 LLM 可导航的层级目录树，再让 agent 通过 tree search 找到精确页面或段落。

这和用户提出的 memory graph 非常相关：用户方案中的 day → topic → subtopic → evidence 本质上也是一种“让 LLM 先读结构索引，再按需下钻原文”的 tree-search memory。PageIndex 可以看作 THTG 在“文档而非会话”场景下的强类比。

**架构要点**

1. **Document → semantic tree index**
   - README 中明确描述 PageIndex 的两步：生成 “Table-of-Contents” 树结构 index，然后通过 tree search 做 reasoning-based retrieval。
   - 对 PDF，`pageindex/page_index.py` 先解析页面与 token，检测/抽取 TOC，判断 TOC 是否带页码，再构造包含 `title / start_index / end_index / nodes` 的树。
   - 对 Markdown，`pageindex/page_index_md.py` 以 heading level 作为层级来源，并可为节点添加 summary/text/node_id。

2. **递归拆分 large node**
   - `process_large_node_recursively` 会检查节点覆盖页数和 token 数；当节点过大时，对该节点对应的 page slice 再跑 `meta_processor(... mode='process_no_toc')`，生成子树。
   - 这与本研究建议的 topic 递归停止条件完全对应：当 topic span 太大、token 太多、信息密度太高时才继续拆，而不是无条件深挖。

3. **TOC-aware fallback pipeline**
   - `tree_parser` 先 `check_toc`，如果找到带页码 TOC，就走 `process_toc_with_page_numbers`；否则退到 `process_no_toc`。
   - `meta_processor` 会校验 TOC accuracy，并在准确率不足时从 with-page-number 降级到 no-page-number，再降级到 no-TOC processing。
   - 这个 fallback design 对 memory graph 也有启发：如果 session 原生结构强（issue/task/commit/test markers），就用结构；如果结构弱，再让 LLM 做 topic induction。

4. **Verification and repair**
   - PageIndex 构树后会用 `verify_toc` 检查标题/页码映射，发现错误后通过 `fix_incorrect_toc_with_retries` 修复。
   - 对 long-session memory，这对应“summary/edge critic”：topic tree 不是 LLM 生成后就可信，必须抽样验证 source spans 是否能支撑 node/edge。

5. **Retrieval as tools, not as prompt stuffing**
   - `PageIndexClient` 暴露三类工具：`get_document`、`get_document_structure`、`get_page_content`。
   - agentic demo 将这三个函数注册给 OpenAI Agents SDK：agent 先取 metadata，再看 structure，最后只取精确 pages。
   - 这正是 memory graph 应采用的 progressive disclosure：先给 topic index，不把 evidence 全塞进 prompt。

6. **Workspace persistence**
   - `PageIndexClient` 可用 workspace 存储每个 document 的 JSON 和 `_meta.json`。
   - 保存时对 PDF structure 去掉重文本字段，页面内容单独缓存，并按需 lazy-load。
   - 对 memory graph，这提示我们：summary/tree 与 raw evidence 应分离存储；默认检索返回轻量结构，只有必要时加载原始 evidence。

**数据模型抽象**

PageIndex 的核心数据形态：

```json
{
  "doc_id": "uuid",
  "type": "pdf|md",
  "doc_name": "...",
  "doc_description": "...",
  "page_count": 120,
  "structure": [
    {
      "title": "Risk Factors",
      "node_id": 12,
      "start_index": 21,
      "end_index": 28,
      "summary": "...",
      "nodes": []
    }
  ],
  "pages": [
    { "page": 21, "content": "..." }
  ]
}
```

映射到 THTG：

- `doc_id` ≈ `day_id / session_id / task_id`
- `structure node` ≈ `TopicNode / SubtopicNode`
- `start_index/end_index` ≈ `source_spans`
- `page content` ≈ `EvidenceLeaf`
- `get_document_structure` ≈ high-level memory route
- `get_page_content` ≈ evidence fetch

**检索/更新流程**

1. Index time：解析文档，构造树，必要时生成节点 summary/doc description。
2. Query time：agent 调 `get_document` 理解范围。
3. Query time：agent 调 `get_document_structure` 获取无正文结构。
4. Reasoning：agent 根据 tree node title/summary 推理相关页码。
5. Evidence fetch：agent 调 `get_page_content('5-7')` 拿局部原文。
6. Answer：基于少量 evidence 回答。

**与用户方案的对比**

| 维度 | 用户方案 / THTG | PageIndex |
|---|---|---|
| 输入对象 | agent session / tool trace / discussion | PDF 或 Markdown 文档 |
| 顶层索引 | day/session/task | document |
| 中间节点 | topic/subtopic/decision/artifact | TOC-like section node |
| evidence 定位 | turn span / command / file / raw log | page range / line number |
| 检索方式 | memory intent → topic route → graph expansion → evidence | agent reads structure → tree search → page fetch |
| 是否 vectorless | 可混合 vector/BM25/graph | 主打 no vector DB |
| temporal validity | 需要一等支持 | 非重点 |
| edge graph | topic/entity typed edges | 主要是 parent/child tree |

**可借鉴点**

- **强烈支持用户的 tree-first 方向**：PageIndex 证明“先给结构，再推理下钻”在长上下文检索里很有价值。
- **node range 是关键字段**：THTG 的每个 topic/subtopic 必须有明确 `source_spans`，类似 PageIndex 的 `start_index/end_index`。
- **不要默认向量化所有东西**：对于高结构化 session，tree search 可能比 embedding 更可解释、更省钱。
- **retrieval API 应该分层**：`get_memory_scope`、`get_topic_structure`、`get_evidence(spans)` 这类工具比一次性 `search_memory` 更利于 agent 自主推理。
- **递归构造要有阈值**：PageIndex 用页数/token 阈值处理 large node；THTG 可用 turn 数/token 数/decision 密度/查询热度做阈值。

**局限**

- PageIndex 面向单文档或文档集合，不处理 session 状态变化、用户新指令覆盖旧指令、旧结论被测试推翻等 temporal memory 问题。
- 它的关系主要是 parent/child，不提供 typed semantic edges、supersession、contradiction、dependency graph。
- vectorless tree search 依赖 LLM 正确理解结构；如果 topic label/summary 质量低，召回会偏。
- 文档结构通常比 coding session 更稳定；agent memory 需要额外处理噪声、工具失败、重复尝试和未完成任务。

**对本设计的结论**

PageIndex 是 THTG 的强工程参照：memory graph 的第一版不一定要上复杂图数据库，可以先实现类似 PageIndex 的 **结构索引 + reasoning-based traversal + evidence fetch tools**。区别是 THTG 必须在 PageIndex-style tree 之上增加 temporal validity、typed cross-session edges、artifact provenance 和 conflict handling。

---

### 2.10 agentmemory：hook-captured coding-agent memory with hybrid search and temporal graph

**参考来源**

- agentmemory GitHub README: https://github.com/rohitg00/agentmemory
- agentmemory package metadata: https://github.com/rohitg00/agentmemory/blob/main/package.json
- agentmemory types: https://github.com/rohitg00/agentmemory/blob/main/src/types.ts
- observe pipeline: https://github.com/rohitg00/agentmemory/blob/main/src/functions/observe.ts
- compression pipeline: https://github.com/rohitg00/agentmemory/blob/main/src/functions/compress.ts
- consolidation pipeline: https://github.com/rohitg00/agentmemory/blob/main/src/functions/consolidate.ts
- graph extraction/query: https://github.com/rohitg00/agentmemory/blob/main/src/functions/graph.ts
- temporal graph: https://github.com/rohitg00/agentmemory/blob/main/src/functions/temporal-graph.ts
- graph retrieval: https://github.com/rohitg00/agentmemory/blob/main/src/functions/graph-retrieval.ts
- smart search: https://github.com/rohitg00/agentmemory/blob/main/src/functions/smart-search.ts

**核心定位**

agentmemory 是本次补充调研中与用户目标最直接相关的项目：它不是通用文档 RAG，而是面向 Claude Code、Cursor、Gemini CLI、Codex CLI、Hermes、OpenClaw、OpenCode 等 coding agents 的持久化记忆系统。README 将它描述为“searchable database behind sticky notes”：不是把 CLAUDE.md/MEMORY.md 越写越长，而是在后台捕获 agent 行为、压缩成结构化 memory，并在下一次 session start 时按 token budget 注入相关上下文。

**架构要点**

1. **Hook-based capture layer**
   - README 的 pipeline 从 `PostToolUse hook fires` 开始；代码里的 `observe.ts` 注册 `mem::observe`，验证 `sessionId / hookType / timestamp`，为每条观察生成 `obs_*` ID。
   - 捕获内容包括 prompt、tool input/output、tool failure、session start/end、subagent lifecycle、pre-compact 等。
   - 这对长 session 很关键：memory 不是依赖 agent 主动总结，而是从工具层自动捕获。

2. **Dedup + privacy before storage**
   - `observe.ts` 在写 raw observation 前做 SHA/dedup window，并通过 `stripPrivateData` 清洗 secrets/API keys/private tags。
   - 这比事后总结安全：敏感信息不应先进入 long-term memory 再被删除。

3. **RawObservation → CompressedObservation**
   - `types.ts` 中 `RawObservation` 保留 hook、tool、prompt、raw payload。
   - `compress.ts` 将 raw observation 解析成 `CompressedObservation`：`type / title / facts / narrative / concepts / files / importance / confidence`。
   - 这与 THTG 的 EvidenceLeaf → Topic/Decision/ArtifactNode 很接近：先保真存 raw，再生成可检索结构化摘要。

4. **Search index and hybrid retrieval**
   - README 描述三路召回：BM25、Vector、Graph，并用 RRF 融合。
   - `search.ts` 维护 BM25-like SearchIndex，支持 project/cwd filter、format compact/full/narrative、token_budget。
   - `smart-search.ts` 默认返回 compact results，用户/agent 再用 expandIds 展开具体 observation。
   - 这与本文推荐的 progressive disclosure 一致：先返回 compact memory candidates，再按需展开证据。

5. **4-tier memory consolidation**
   - README 将 memory 分为 Working、Episodic、Semantic、Procedural 四层。
   - `consolidate.ts` 按 concepts 聚合高 importance observations，生成长期 `Memory`，类型包括 `pattern / preference / architecture / bug / workflow / fact`。
   - `Memory` 支持 `version / parentId / supersedes / sourceObservationIds / isLatest`。
   - 这比很多 memory 系统更贴近用户的“长 session 目标完成”：它区分 raw working trace 与长期知识，并支持 memory evolution。

6. **Knowledge graph and temporal graph**
   - `graph.ts` 从 compressed observations 抽取 `GraphNode` 与 `GraphEdge`，并按 `(name,type)` 合并 node，按 `(source,target,type)` 合并 edge。
   - `graph-retrieval.ts` 通过 entity matching 找 graph nodes，再 BFS 扩展邻居，返回 observation IDs 和 graphContext。
   - `temporal-graph.ts` 进一步支持 relationship 的 `valid_from / valid_to`、`tcommit / tvalid / tvalidEnd`、reasoning、alternatives、version、isLatest、supersededBy，并提供 temporal-query/differential-state。
   - 这与本文对 THTG 的关键建议高度一致：memory graph 必须支持 temporal validity 和 supersession，而不是只做静态 related_to。

7. **State/KV layout**
   - `state/schema.ts` 中 KV scopes 包括 sessions、observations(sessionId)、memories、summaries、metrics、relations、profiles、graphNodes、graphEdges、semantic、procedural、audit、actions、checkpoints、lessons、crystals、slots 等。
   - 这说明 agentmemory 不是单一向量库，而是围绕 agent lifecycle 的多集合状态系统。

8. **MCP/REST/tool surface**
   - README 列出 `memory_recall`、`memory_save`、`memory_smart_search`、`memory_file_history`、`memory_sessions`、`memory_timeline`、`memory_profile`、`memory_relations`、`memory_graph_query`、`memory_consolidate` 等工具。
   - 对 THTG 而言，这提示 memory graph 应该暴露多个窄工具，而不是只暴露一个通用 search。

9. **Evaluation and cost claims**
   - README 给出 LongMemEval-S retrieval metrics 与 token savings 表：用 R@5/R@10/MRR、tokens/year、cost/year 作为质量/成本指标。
   - 不论这些数字是否能直接迁移，它选择的指标本身值得借鉴：memory graph 必须以“召回准确 + token 节省 + 可恢复性”评价，而不是只看图结构是否漂亮。

**数据模型抽象**

agentmemory 的关键对象：

```ts
interface Session {
  id: string
  project: string
  cwd: string
  startedAt: string
  endedAt?: string
  status: 'active' | 'completed' | 'abandoned'
  observationCount: number
  summary?: string
}

interface CompressedObservation {
  id: string
  sessionId: string
  timestamp: string
  type: 'file_read' | 'file_write' | 'command_run' | 'conversation' | 'decision' | 'discovery' | 'error' | ...
  title: string
  facts: string[]
  narrative: string
  concepts: string[]
  files: string[]
  importance: number
  confidence?: number
}

interface Memory {
  type: 'pattern' | 'preference' | 'architecture' | 'bug' | 'workflow' | 'fact'
  title: string
  content: string
  concepts: string[]
  files: string[]
  sessionIds: string[]
  strength: number
  version: number
  supersedes?: string[]
  sourceObservationIds?: string[]
  isLatest: boolean
}
```

映射到 THTG：

- `Session` ≈ `DaySessionNode` / `TaskSessionNode`
- `CompressedObservation` ≈ `EvidenceLeaf` 与 `Decision/Artifact/Blocker candidate`
- `Memory` ≈ 长期 semantic/procedural node
- `GraphNode/GraphEdge` ≈ entity/fact relation layer
- `GraphRetrievalResult` ≈ graph expansion 返回 observation evidence
- `MemorySlot` ≈ Letta-style pinned/core memory block

**检索/更新流程**

1. Hook 捕获 raw observation。
2. Dedup + privacy filtering。
3. 存 raw observation。
4. LLM compression 生成 facts/concepts/files/narrative/importance。
5. 写入 BM25/vector index。
6. session end/stop 时生成 summary；可选 graph extraction、slot reflection。
7. consolidation 将多条 observations 聚合成长期 Memory，并通过 supersedes/version 演化。
8. SessionStart 时加载 project profile，并通过 hybrid search + graph retrieval 取 top-K，上限由 token budget 控制。
9. Agent 使用 MCP/REST 工具继续 search、expand、timeline、graph query、consolidate。

**与用户方案的对比**

| 维度 | 用户方案 / THTG | agentmemory |
|---|---|---|
| 捕获方式 | 设想中偏 day/session closeout summary | hooks 自动捕获 every tool use / prompt / lifecycle |
| 顶层切片 | day/session + topic | session/project/cwd + observations + memories |
| 内部层级 | day → topic → subtopic → evidence | working → episodic → semantic → procedural consolidation |
| graph | topic/entity typed edges | GraphNode/GraphEdge + BFS + temporal graph |
| 时间语义 | 本文建议 valid_from/valid_to/supersedes | temporal graph 中已有 tvalid/tvalidEnd/version/supersededBy |
| 检索 | topic route + graph expansion + evidence fetch | BM25 + vector + graph RRF, compact then expand |
| context budget | 本文建议 progressive disclosure | README 明确 SessionStart token budget 默认 2000 |
| 生产集成 | 待设计 | MCP/REST/hooks/viewer/plugin 多 agent 集成 |

**可借鉴点**

- **memory construction 应从 hook capture 开始**：只靠日终 LLM 总结容易漏掉 tool failures、尝试路径、文件访问模式。THTG 应保留 raw observation stream。
- **day slice 之外必须有 session/project/cwd/branch/task index**：agentmemory 的 Session schema 说明 coding-agent memory 首先需要 workspace/project 维度。
- **CompressedObservation 是很好的中间层**：在 TopicNode 前增加 observation compression，可以降低 tree induction 成本。
- **consolidation 可作为 tree 的上游候选**：先把 observations 聚成 concepts/memories，再由 LLM 生成 topic tree，比直接读全天 raw logs 更便宜。
- **Temporal graph 设计可直接吸收**：THTG 的 edge schema 应包括 `tcommit/tvalid/tvalidEnd/version/isLatest/supersededBy/context.reasoning`。
- **retrieval API 应 compact-first**：先返回 title/type/score/timestamp，再 expand observation；这能显著控制 token。
- **评估指标应内置**：R@K、MRR、token savings、session diversity、access strengthening、stale memory rate 应作为系统指标。

**局限**

- agentmemory 的主路径更像 “searchable memory database + hybrid retrieval”，不是显式的 day/topic tree；它解决 cross-session recall，但不一定给人类一个清晰的 topic hierarchy。
- graph extraction 如果只从 compressed observations 生成，可能继承 compression loss；必须保留 sourceObservationIds 并支持回查 raw。
- README 中的性能/成本数字需要在本地目标 workload 上复测，不能直接视作 THTG 的预期收益。
- hooks 捕获 every tool use 会带来隐私、存储膨胀和清理策略压力；auto-forgetting/governance 是必要组件。
- temporal graph 的 LLM extraction 成本可能较高，应放在 session end/background，而不是每个 tool call 热路径。

**对本设计的结论**

agentmemory 是用户目标最接近的 production-shaped reference。它提示 THTG 不应只是“每天总结成图”，而应是：

1. hook-level raw observation capture；
2. privacy/dedup/filter；
3. observation compression；
4. day/topic tree induction；
5. semantic/procedural consolidation；
6. temporal graph extraction；
7. compact-first hybrid retrieval；
8. token-budgeted context injection。

换句话说，PageIndex 证明 tree-first retrieval 的价值，agentmemory 则证明 coding-agent memory 需要 lifecycle hooks、multi-tier consolidation、hybrid search、temporal graph 和 MCP/tool integration。二者合并后，THTG 的落地架构会更完整。

---

## 3. 架构对比总表

| 项目 | 主要数据单元 | 层级结构 | 关系/边 | 时间语义 | 写入方式 | 检索方式 | 对本方案的价值 | 主要风险 |
|---|---|---|---|---|---|---|---|---|
| Graphiti/Zep | Episode, Entity, Fact | 非摘要树，偏 KG | typed facts with temporal validity | 强 | 增量 ingest | semantic + keyword + graph + temporal | temporal validity、provenance、动态事实 | 实现复杂，topic 可读性不足 |
| GraphRAG | Text unit, Entity, Community report | 多层 community summaries | entity relationships + community membership | 弱/需扩展 | batch pipeline | local/global/DRIFT | high-level topic/report 与 global query | 构建成本高，静态 corpus 假设 |
| RAPTOR | Chunk, Summary node | 递归摘要树 | parent-child | 弱 | batch tree build | multi-level retrieval | topic tree 化直接参考 | 无 typed edge/conflict |
| PageIndex | Document, section node, page/line content | TOC-like tree | parent-child; section/page range | 弱 | document index build + workspace persistence | LLM tree search + exact page/line fetch | tree-first/vectorless/progressive evidence fetch 的工程参照 | 非 agent memory；缺 temporal/typed semantic edges |
| A-MEM | Atomic memory note | linked notes network | semantic links | 中 | agentic add/update | vector + linked notes | topic edge、memory evolution | 标签漂移，graph 变毛球 |
| Mem0 | Memory item, entity link | API memory layer | graph/entity boosting | 中 | per interaction extraction | hybrid search + ranking | 生产化成本/延迟指标 | 抽象较黑盒，OSS/Platform 差异 |
| agentmemory | Session, RawObservation, CompressedObservation, Memory, GraphNode/GraphEdge | working/episodic/semantic/procedural consolidation | relation graph + temporal graph + supersession | 强 | hooks capture + compression + session-end consolidation | BM25 + vector + graph RRF; compact then expand | 最接近 coding-agent 长 session memory 的参考；可吸收 hook capture、temporal graph、token budget | 不主打 day/topic tree；hook 全量捕获带来隐私/存储治理成本 |
| LangMem/LangGraph | semantic/episodic/procedural memory | namespace/store | 不主打 graph | 中 | hot path + background | direct/semantic/filter | memory taxonomy、写入时机 | 缺少 graph navigation |
| Letta/MemGPT | memory block, archival passage | core vs archival hierarchy | 不主打 graph | 中 | self-editing + tools | always-visible + tool search | context budget governance | block silent corruption |
| LightRAG | entity/relation/text unit | high/low dual-level | graph-enhanced relation | 中 | incremental | graph + vector retrieval | 去重、轻量增量、高低层检索 | agent memory schema 不足 |

---

## 4. 建议的 Memory Graph 数据模型

### 4.1 Node 类型

建议不要只用 `TopicNode`，而是把 topic 当作导航节点，把不同 memory 种类拆开。

```ts
type MemoryNode =
  | DaySessionNode
  | TopicNode
  | SubtopicNode
  | DecisionNode
  | ArtifactNode
  | BlockerNode
  | ProcedureNode
  | EvidenceLeaf
  | EntityNode
```

#### DaySessionNode

字段：

- `id`: `day:2026-05-13[:repo][:branch]`
- `date_start`, `date_end`
- `session_ids` / `thread_ids`
- `goals`: 当日目标列表
- `top_topics`: high-level topic IDs
- `summary_256`: 极短摘要
- `summary_1024`: 用于 review 的较长摘要
- `token_cost_in`, `token_cost_out`
- `source_log_refs`

用途：

- 顶层 calendar index。
- agent 进入长 session 时先读最近 N 天的 `summary_256`，必要时展开。

#### TopicNode

字段：

- `id`: stable hash from date + label + source spans
- `label`: 人可读 topic 名
- `kind`: `goal | issue | design | implementation | debugging | research | review | ops`
- `summary`
- `status`: `open | resolved | superseded | stale | archived`
- `salience`: 0-1
- `confidence`: 0-1
- `source_spans`: raw turn IDs / file refs / command refs
- `child_ids`
- `entity_ids`
- `artifact_ids`
- `created_at`, `updated_at`

用途：

- day 内主要导航。
- 跨 day high-level 关联的主对象。

#### SubtopicNode

字段基本同 TopicNode，但多 `parent_topic_id` 和 `depth`。

用途：

- 对复杂 topic 递归展开。
- 停止条件达到后连接 EvidenceLeaf。

#### DecisionNode

字段：

- `decision`: 做了什么判断或选择
- `rationale`: 关键理由
- `constraints`: 约束
- `rejected_alternatives`
- `valid_from`, `valid_to`
- `superseded_by`
- `evidence_refs`

用途：

- coding agent 最常用：恢复之前为何这样实现。

#### ArtifactNode

字段：

- `artifact_type`: `file | commit | test | report | plan | issue | PR | dataset`
- `path_or_url`
- `version`: commit hash / timestamp
- `summary`
- `produced_by_topic`
- `verified_by`

用途：

- 把 memory 连接到真实工作产物，而不是只停留在聊天摘要。

#### BlockerNode

字段：

- `blocker`
- `status`: `active | mitigated | resolved | obsolete`
- `root_cause`
- `recovery_attempts`
- `resolution`
- `evidence_refs`

用途：

- 长 session 里最容易被遗忘的是 blocker 和已尝试方案。

#### ProcedureNode

字段：

- `rule`
- `scope`
- `trigger`
- `source`
- `confidence`
- `last_validated_at`

用途：

- 类似 LangMem procedural memory / Letta memory block。
- 应进入更高优先级 retrieval 或 read-only core memory。

#### EvidenceLeaf

字段：

- `source_type`: `message | tool_output | file_snapshot | test_output | web_source`
- `source_ref`
- `span_start`, `span_end`
- `checksum`
- `excerpt_summary`

用途：

- 防止 summary hallucination。
- 支持 audit 与重新摘要。

### 4.2 Edge 类型

建议固定核心边类型，避免 LLM 自由生成无限标签。

```ts
type MemoryEdgeType =
  | "contains"
  | "evidence_of"
  | "related_to"
  | "depends_on"
  | "causes"
  | "blocks"
  | "resolves"
  | "contradicts"
  | "supersedes"
  | "continues"
  | "same_entity"
  | "same_task"
  | "uses_artifact"
  | "produced_artifact"
  | "applies_procedure"
```

每条边应有：

- `source_id`, `target_id`
- `type`
- `confidence`
- `rationale_short`
- `evidence_refs`
- `created_by`: `embedding_candidate | llm_verified | human | rule`
- `valid_from`, `valid_to`
- `last_checked_at`

关键原则：

- `related_to` 只能作为低价值弱边；优先用更具体边。
- `contradicts` / `supersedes` 必须要求 evidence。
- `same_entity` 可由 deterministic normalization + embedding candidate 得到，但仍需要 collision protection。

---

## 5. 构造流程建议

### 5.1 Ingestion：原始日志先不可变保存

每天/session 结束时先存：

- raw messages；
- tool calls / outputs；
- file refs；
- commands and exit codes；
- created/modified artifacts；
- user overrides；
- final answer；
- token usage if available。

这层不要被 LLM 改写，只允许 append。

### 5.2 Day slicing：时间是导航，不是唯一边界

每日切片建议：

```json
{
  "day_id": "2026-05-13",
  "repo": "Corgi_E2E",
  "sessions": ["019e20a7-..."],
  "goals": ["memory graph research"],
  "tasks": ["autoresearch-goal"],
  "top_topic_count": 6,
  "raw_refs": ["rollout...jsonl"]
}
```

但还要维护 secondary index：

- by repo；
- by branch；
- by issue/change package；
- by goal；
- by file/module；
- by user constraint；
- by artifact。

### 5.3 当日 topic induction

输入：当日 raw session + artifact metadata。

输出：high-level topics。

LLM prompt 应要求：

- topic 彼此尽量独立；
- 每个 topic 有 source spans；
- 给出 topic kind/status/salience；
- 不确定时标低 confidence；
- 不允许无证据结论。

示例 JSON：

```json
{
  "topics": [
    {
      "label": "Memory graph research design",
      "kind": "research",
      "status": "resolved",
      "summary": "...",
      "source_spans": ["turn:12-37", "file:wiki/research/..."],
      "salience": 0.92,
      "confidence": 0.88
    }
  ]
}
```

### 5.4 Topic edge candidate generation

不要直接 `for every pair topic_i topic_j ask LLM`。

建议三阶段：

1. **Cheap candidate retrieval**
   - topic embedding cosine top-K；
   - entity overlap；
   - artifact/path overlap；
   - same goal/issue/user constraint；
   - temporal adjacency。

2. **Rule edges**
   - parent/child: deterministic；
   - produced_artifact: from tool/file metadata；
   - evidence_of: from source spans；
   - same_task: from issue/goal IDs。

3. **LLM verified semantic edges**
   - 只对 top-K 候选问 LLM；
   - 要求 edge type、rationale、evidence；
   - 低 confidence 不入主图，放 pending edge。

这样可以把 pairwise `O(n²)` 降为 `O(nK)`。

### 5.5 Topic recursive expansion

对每个 high-level topic 继续构造 subtopics，但设置停止条件：

- topic token span < 1,500：不再拆；
- children 数量 < 2：不再拆；
- summary 已能覆盖关键 decision/artifact/blocker：不再拆；
- 查询热度低且 salience 低：延迟拆；
- 最大深度建议 3：`day → topic → subtopic → evidence`。

递归时要把 subtopic 与 parent summary、source spans 一起传入，避免漂移。

### 5.6 Cross-day high-level association

对所有历史 high-level topic 建关联时，必须避免全量对比。

推荐：

1. 对新 topic 生成 retrieval query：label + summary + entities + artifacts。
2. 从历史 high-level topic index 检索 top 20-50。
3. 用 deterministic filters 提升候选：same repo/branch/issue/file/user constraint。
4. LLM 验证 top 5-10。
5. 输出 typed cross-day edges：
   - `continues`
   - `same_task`
   - `supersedes`
   - `contradicts`
   - `depends_on`
   - `reuses_artifact`

### 5.7 Retrieval：progressive disclosure

查询时按以下路径：

1. **Intent classify**
   - 是 current task recovery？
   - 是 historical why？
   - 是 code artifact lookup？
   - 是 procedural lesson？
   - 是 global summary？

2. **Top-level route**
   - 查询 day/topic high-level index。
   - 返回少量 candidate topics。

3. **Graph expansion**
   - 展开 typed neighbors：same_task、supersedes、blocks、produced_artifact。
   - 对弱 related_to 限制数量。

4. **Tree descent**
   - 对命中 topic 下钻 subtopic。
   - 只在需要证据时取 EvidenceLeaf。

5. **Context assembly**
   - prompt 中按优先级组织：
     1. current invariant constraints / procedural memory；
     2. current active topic summaries；
     3. relevant decisions/blockers/artifacts；
     4. raw evidence excerpts only when needed。

---

## 6. 成本控制设计

### 6.1 写入成本

- 前台 hot path 只写关键 user instruction、blocking decision、artifact refs。
- day/session summary 放后台生成。
- topic recursion lazy：只有 salience 高或查询频繁的 topic 才展开。
- edge generation candidate-based，避免全 pairwise。
- 对 raw turns 先 chunk/metadata，再让 LLM 处理高度压缩输入。

### 6.2 检索成本

- 默认检索 high-level topic，不直接检索 raw logs。
- local/global query 分流：
  - local query 下钻少数 topic；
  - global query 聚合 topic summaries，不取 evidence。
- 用 metadata filters 缩小范围：repo、branch、date range、memory kind、artifact path。
- 对同一 active goal 维护 short-lived retrieval cache。

### 6.3 token 成本

建议维护指标：

- `full_context_tokens`：不用 memory graph 时需要带入的历史 token。
- `retrieved_context_tokens`：实际带入 prompt 的 memory tokens。
- `token_savings_ratio = 1 - retrieved/full`。
- `answer_correction_rate`：因 memory 错误导致重答/返工比例。
- `evidence_fetch_rate`：需要下钻 raw evidence 的比例。

### 6.4 Precision / Performance / Token 使用横向对比

这一节把前面提到的项目放到同一张工程决策表里。需要先说明口径：

- **Precision** 不是单纯 Recall@K，而是“取回来的 memory 是否相关、是否仍然有效、是否能追溯到证据、是否会把旧结论误当成当前事实”。对 agent memory 来说，stale fact 和 unsupported summary 比漏召回更危险。
- **Performance** 分成三段：写入/ingest 延迟、后台维护成本、查询/组装上下文延迟。很多项目把高成本放到后台 indexing，所以 query 看起来快，但 daily/session build 仍要付费。
- **Token 使用** 也分成两类：前台 prompt 注入 token，以及后台 extraction/summarization/ranking 的 LLM token。只看“最终注入了多少 token”会低估 GraphRAG、RAPTOR、agentmemory 这类系统的构建成本。
- 表中 **[公开指标]** 表示项目 README、paper 或官方文章直接给出的数字；**[架构推断]** 表示基于其数据模型和检索路径对 THTG 场景的工程判断，不能当作该项目的 benchmark 声明。

| 项目 | Precision / faithfulness | Performance / latency | Token 使用方式 | 公开指标或可引用结论 | 对 THTG 的含义 |
|---|---|---|---|---|---|
| Graphiti/Zep | **高，尤其适合动态事实。** Episode provenance、bi-temporal fact、automatic invalidation 能降低“旧事实继续污染当前回答”的概率；缺点是 topic 可读性不如树。 | **增量写入优于 batch KG。** README 强调不需要完整重算 graph，查询通常是 sub-second；但 ingest 仍依赖 LLM structured extraction、embedding、graph DB/full-text index。 | Query token 可以很低，因为返回 structured fact/context；写入端 token 主要消耗在 episode → entity/fact extraction 和 entity summary 更新。 | [公开指标] Graphiti README 称 hybrid semantic+keyword+graph retrieval、explicit bi-temporal tracking、typically sub-second query latency。[1][3] | THTG 应吸收 temporal validity、supersedes、provenance 字段；不要只做“日期摘要”，否则 precision 会被 stale memory 拉低。 |
| Microsoft GraphRAG | **global question precision 强。** Community reports 适合跨文档/跨主题 synthesis；local search 更适合实体级 precision。风险是 report summary 若无 evidence drilldown 会产生 faithfulness gap。 | **indexing 成本高、query 可能重。** Batch entity extraction、relationship extraction、community detection、report generation 都贵；dynamic community selection 可以降低 global search 的 map-reduce 成本。 | Token 主要花在 indexing summaries 和 global search map-reduce；dynamic search 通过 rating/pruning 减少要喂给生成模型的 community reports。 | [公开指标] Microsoft Research 的 dynamic community selection 在 AP News 50 个 global questions 上，与 static global search 质量相近，并报告 level 1 平均 token cost 降低 77%。[4][5][6] | 不适合作为 daily agent memory 的默认热路径；适合周期性 weekly/monthly global report 或“跨项目总览”层。 |
| RAPTOR | **中高，适合多跳摘要问题。** Tree summaries 能在高层保留全局语义，复杂 QA 上优于 flat chunks；风险是 summary node 若没有 raw span，会把压缩错误放大。 | **batch 构树成本中高。** Chunk embedding、clustering、recursive summarization 都是离线成本；query 可在多层树中检索，成本相对可控。增量更新弱。 | 用后台 summarization token 换取前台少读 raw chunk；越高层越省 prompt token，但越需要 evidence fallback。 | [公开指标] RAPTOR paper 报告 GPT-4 + RAPTOR 在 QuALITY benchmark 上比此前最好结果高 20% absolute accuracy。[7][8][9] | THTG 的 topic tree 可以借鉴 RAPTOR，但每个 summary node 必须保存 source_spans 和 confidence；否则 precision 会输给 PageIndex-style evidence fetch。 |
| PageIndex | **高 evidence precision。** 它先暴露 TOC/tree，再用 LLM tree search 下钻到 page/line，减少 vector similarity “看起来相关但答非所问”的风险；缺 temporal/conflict 语义。 | **查询无需 vector DB，但依赖多步 tool/LLM traversal。** Index build 会用 LLM 构造/校验结构；query 先读小结构，再取精确页面，适合长文档。 | 最核心优势是 **structure-first, content-later**：先消耗少量结构 token，只有命中后才取页面/段落原文。 | [公开指标] README 称 PageIndex powering 的 Mafin 2.5 在 FinanceBench 达到 98.7% accuracy。[26][27][28][29][30] | THTG 查询默认应 PageIndex 化：先给 day/topic tree，再按需 fetch evidence leaf；这是 token efficiency 和 explainability 的最佳 MVP 路径。 |
| A-MEM | **中高但依赖 link quality。** Agentic note evolution 和 linked memory 能提升 related-context precision；但自动 link/tag 容易形成“毛球图”，弱边过多会降低 Precision@K。 | **写入成本随历史规模增长。** 每条 memory add/update 都可能触发 link discovery、note evolution 和反思；需要 candidate prefilter。 | 后台 LLM token 用在 memory note 生成、关联、更新；前台 retrieval 可只带少量 linked notes，但要限制 expansion。 | [公开结论] A-MEM paper/代码强调 agentic memory update、dynamic linking、memory evolution，而不是静态 append-only notes。[10][11][12] | THTG 可以吸收“可演化 topic note”和 semantic links，但必须设置 edge budget、decay、candidate sampling，避免 precision 被过多 weak related_to 稀释。 |
| Mem0 | **高于 naive/full-context memory baseline。** Base memory extraction + graph memory 能覆盖 single-hop、temporal、multi-hop、open-domain；但平台抽象较高，细粒度 evidence/fact invalidation 需要额外设计。 | **公开指标很强。** 它把常用 memory 放进可检索层，避免每次塞 full context；但真实写入延迟取决于 extraction、ranking、向量/图存储。 | 目标是用 persistent memory 替代 full-context stuffing；token savings 主要来自“只取相关 memory item”，而不是把所有对话重摘要。 | [公开指标] Mem0 paper 报告相对 OpenAI memory 的 LLM-as-a-Judge 指标 +26%，graph memory 比 base overall score 约 +2%，相对 full-context p95 latency 低 91%，token cost 节省超过 90%。[13][14][15] | Mem0 证明 memory layer 的 ROI 可以用 accuracy/latency/token 同时衡量；THTG 评估也应同时报告这三类指标。 |
| agentmemory | **很接近 coding-agent 场景。** RawObservation → CompressedObservation → Memory，再叠加 BM25/vector/graph RRF 和 temporal graph；BM25 fallback 对 code/path/exact strings 很重要。 | **前台 hook 写入轻，后台压缩/合并重。** SQLite/local embedding 降低基础设施延迟；session-end consolidation 适合把贵任务移出 hot path。全量 hook 需要隐私和存储治理。 | README 的核心模式是 compact-first：下一次 session 注入相关 compressed context，而不是把 CLAUDE.md/MEMORY.md 不断增长；也支持 token budgeted injection。 | [公开指标] README 报告 LongMemEval-S R@5 95.2%、R@10 98.6%、MRR 88.2%；token 表称 agentmemory 约 170K tokens/year、约 1,900 tokens/session，并标注 92% fewer tokens。[31][32][33][34][35][36][37][38][39][40] | THTG 应直接吸收 hook capture、4-tier consolidation、BM25+vector+graph、temporal graph、token budget injection；再补上用户想要的 day/topic tree 可读导航。 |
| LangMem/LangGraph | **取决于应用 schema。** semantic/episodic/procedural taxonomy 清晰，但不自动保证 graph precision；如果 extraction prompt 太宽，会牺牲 precision 换 recall。 | **可控。** 可选择 hot path 写入或 background 写入；LangGraph persistence/checkpointer 让 agent state 恢复快，但 memory search 质量取决于 store/index。 | Token 花在 memory extraction/update prompt 和 runtime retrieved memories；优势是 developer 可以精确控制 namespace、filter、更新时机。 | [公开结论] LangMem docs 把 long-term memory 分成 semantic、episodic、procedural，并讨论 hot path vs background memory formation。[16][17][18] | THTG 的 schema/taxonomy 可以借鉴 LangMem；但必须另加 tree/edge/evidence 层，否则只是“有分类的 memory store”。 |
| Letta/MemGPT | **core memory precision 高，archival memory recall 高。** Always-visible memory blocks 对身份、偏好、当前约束很准；archival search 适合长尾，但 self-editing block 可能悄悄腐化。 | **核心块查询最快但占上下文。** Archival memory 通过工具检索会增加 agent step/latency；context hierarchy 清晰，适合预算治理。 | 典型 token 策略是 core memory 常驻、archival memory 按需 search/fetch；把“必须永远可见”和“可检索”分层。 | [公开结论] Letta docs 明确 memory blocks、archival memory、context hierarchy、MemGPT architecture。[19][20][21][22] | THTG 应有一小块 pinned invariant/procedural memory，不要所有内容都走 day tree；但 pinned 区必须有审计和衰减，防止 stale rule 常驻。 |
| LightRAG | **中高，强调 high/low dual-level retrieval。** 结合实体/关系/文本单元，既能取局部细节，也能取全局关系；但不是专门为 agent temporal memory 设计。 | **比重型 GraphRAG 更轻。** Paper 强调 simple/fast 和 incremental update；实际性能取决于 LLM extraction、embedding、graph index。 | 通过 dual-level retrieval 减少不必要上下文；但 build/update 仍要为 entity/relation extraction 支付 token。 | [公开结论] LightRAG paper abstract 强调 retrieval accuracy 和 efficiency 相比既有方法提升，并支持快速新数据整合。[23][24][25] | 可作为 THTG 的 lightweight graph-RAG baseline；但需要补 temporal validity、session/task schema 和 source-backed topic tree。 |

#### 6.4.1 三个维度下的设计排序

**Precision 优先时**，THTG 不应追求“边越多越好”，而应组合三种机制：

1. **Graphiti-style temporal truth**：`valid_from`、`valid_to`、`supersedes`、`source_episode_id`，解决旧事实污染。
2. **PageIndex-style evidence fetch**：topic summary 只做导航，最终回答尽量能下钻到 raw turn / file / test output。
3. **agentmemory-style exact retrieval fallback**：BM25 或 trigram 对文件路径、错误字符串、issue id、commit hash 比纯 vector 更准。

**Performance 优先时**，把成本从 hot path 移到后台，但不要让后台任务不可控：

1. hot path 只记录 raw observation + metadata + cheap fingerprints；
2. session/day end 再做 compression、topic induction、edge candidate generation；
3. cross-day linking 只对 top-K salient topics 做 candidate search，禁止全量 pairwise；
4. weekly/global report 可以借 GraphRAG，但 daily resume 不应依赖 GraphRAG 全量 batch rebuild。

**Token 优先时**，最优路径不是“更短总结”，而是“更少无关 memory 进入 prompt”：

1. prompt 默认只放 pinned invariants + current task summary + top topic summaries；
2. high-level index 命中后才展开 subtopic；
3. 只有当回答需要 proof、debug 复盘或冲突判定时才 fetch EvidenceLeaf；
4. 每条 retrieved memory 标注 `why_selected`，让后续 evaluator 可以统计 useless memory rate；
5. 把 background LLM token 单独记账，避免把 token 成本藏到 indexing 阶段。

#### 6.4.2 对 THTG MVP 的修正建议

基于上表，THTG MVP 不建议直接实现“完整 temporal KG + GraphRAG + 递归树 + 全自动 linking”的大系统。更稳的顺序是：

1. **PageIndex-style tree-first retrieval 作为默认查询路径**：day/topic/subtopic 只是导航索引，raw evidence 不默认进 prompt。
2. **agentmemory-style hook capture + compact-first retrieval 作为 coding-agent 生命周期入口**：自动捕获 user instruction、tool result、test output、file path、blocker、decision，而不是靠人工写 MEMORY.md。
3. **Graphiti-style temporal validity 作为 precision 保险丝**：任何 decision/constraint/procedure 都必须能被 supersede，并保留旧版本证据。
4. **LightRAG/Mem0-style lightweight hybrid retrieval 作为辅助 ranking**：BM25/vector/graph 都可以参与排序，但最终必须被 tree/evidence 约束。
5. **暂缓 full pairwise edges 与全量 GraphRAG report**：它们会同时拉高 write latency、edge noise、background token；先做 top-K edge candidates 和 weekly report。

因此，THTG 的核心胜负手不是“memory graph 是否足够复杂”，而是能否在 **precision、performance、token** 三者之间形成闭环指标：

```text
memory_write_cost = hot_path_observation_ms + background_llm_tokens + index_update_ms
retrieval_precision = relevant_selected_memories / selected_memories
faithfulness_rate = answers_with_source_supported_claims / answers_with_memory_claims
stale_pollution_rate = answers_using_superseded_memory / memory_using_answers
token_efficiency = useful_memory_tokens / retrieved_memory_tokens
end_to_end_roi = task_success_delta / (latency_delta + token_cost_delta + maintenance_cost)
```


---

## 7. 评估方法

### 7.1 Retrieval quality

构造 gold questions：

- “上次这个 issue 卡住的真实原因是什么？”
- “哪个测试证明 feature 已经完成？”
- “某个用户指令何时覆盖了旧约束？”
- “这个文件之前为何不要修改？”
- “过去 7 天哪些 procedural lessons 应用于当前任务？”

指标：

- Recall@K；
- Precision@K；
- MRR；
- evidence faithfulness；
- stale memory rate；
- contradiction detection rate。

### 7.2 Agent task quality

- task completion rate；
- repeated mistake rate；
- number of unnecessary file reads；
- number of unnecessary web/tool calls；
- time to resume after compaction；
- human correction count。

### 7.3 Cost and latency

- memory build latency；
- p50/p95 retrieval latency；
- token saved；
- LLM calls per session closeout；
- graph node/edge growth rate。

---

## 8. Failure modes 与防护

### 8.1 Summary loss

问题：topic summary 丢掉关键命令、错误文本、用户强约束。

防护：

- EvidenceLeaf append-only；
- summary 必须列出 source spans；
- 高风险 memory 保留原句短摘；
- critic 定期抽查 summary 是否可由 evidence 支撑。

### 8.2 Graph hairball

问题：topic 间全连接或大量 `related_to` 弱边，使检索引入噪声。

防护：

- edge budget per node；
- weak edge TTL；
- typed edge 优先；
- 低置信边不参与默认 retrieval。

### 8.3 Temporal drift

问题：旧 memory 在新状态下已不成立，但仍被召回。

防护：

- `valid_to` / `superseded_by`；
- query 默认偏向 active/current；
- contradiction/supersession edge 强优先；
- stale memory warning。

### 8.4 Date boundary mismatch

问题：一天不是任务边界，跨午夜或多天 issue 会被切断。

防护：

- day index 只是物理分片；
- task/goal index 作为逻辑分片；
- cross-day `continues` edge 必须优先构建。

### 8.5 LLM hallucinated edges

问题：LLM 为不相关 topic 生成 plausible relation。

防护：

- edge 必须带 evidence refs；
- no-evidence edge 降级 pending；
- LLM 只验证候选，不自由枚举所有边；
- 对高影响 edge 做 second-pass critic。

---

## 9. MVP 建议

### Phase 1：可用且低成本的 topic tree memory

目标：先证明省 token 和恢复准确率。

实现：

- hook/raw session/day archive；
- DaySessionNode 与 TaskSessionNode；
- CompressedObservation 中间层；
- high-level TopicNode；
- EvidenceLeaf；
- vector/BM25 hybrid index，或 PageIndex-style vectorless tree search baseline；
- `day → topic → evidence` tree；
- wiki/research 或 markdown/JSONL 持久化。

暂不做：

- 完整 graph DB；
- 复杂 typed edges；
- 自动 conflict resolution。

### Phase 2：typed edges + cross-day links

加入：

- deterministic artifact edges；
- `continues / same_task / supersedes / contradicts / depends_on`；
- cross-day candidate retrieval；
- edge confidence/evidence；
- retrieval expansion policy。

### Phase 3：temporal validity + evaluation suite

加入：

- `valid_from / valid_to`；
- stale/superseded memory filtering；
- gold question suite；
- token/latency metrics；
- automated critic verifying source faithfulness。

### Phase 4：adaptive memory operations

加入：

- hot path critical memory write；
- background summarization；
- procedural memory promotion；
- weekly/monthly merge；
- human correction feedback loop。

---

## 10. 推荐 schema 示例

```json
{
  "nodes": [
    {
      "id": "day:2026-05-13:Corgi_E2E",
      "type": "DaySessionNode",
      "summary_256": "完成 memory graph research goal，比较 Graphiti、GraphRAG、RAPTOR、A-MEM、Mem0、LangMem、Letta、LightRAG，并形成 THTG 设计。",
      "date_start": "2026-05-13T00:00:00+08:00",
      "date_end": "2026-05-13T23:59:59+08:00"
    },
    {
      "id": "topic:memory-graph-design:2026-05-13",
      "type": "TopicNode",
      "kind": "research",
      "label": "Temporal Hierarchical Topic Graph design",
      "status": "resolved",
      "summary": "提出按 day/session 切片、topic tree、typed edges、cross-day high-level links、provenance 和 temporal validity 的 agent memory graph。",
      "source_spans": ["doc:wiki/research/2026-05-13/memory-graph-long-session-agent-memory.md"],
      "salience": 0.95,
      "confidence": 0.9
    },
    {
      "id": "decision:avoid-full-pairwise-topic-edges",
      "type": "DecisionNode",
      "decision": "不要对所有 topic 两两调用 LLM 建边，改用 candidate-based edge verification。",
      "rationale": "完整 pairwise 是 O(n²)，会增加成本和弱边噪声。",
      "evidence_refs": ["section:5.4"]
    }
  ],
  "edges": [
    {
      "source_id": "day:2026-05-13:Corgi_E2E",
      "target_id": "topic:memory-graph-design:2026-05-13",
      "type": "contains",
      "confidence": 1.0
    },
    {
      "source_id": "decision:avoid-full-pairwise-topic-edges",
      "target_id": "topic:memory-graph-design:2026-05-13",
      "type": "evidence_of",
      "confidence": 0.9
    }
  ]
}
```

---

## 11. 对用户方案的最终判断

用户提出的 memory graph 构造方式比“全文总结 + 向量库”更适合 long session agent，因为它同时提供：

- 时间上的 resume 点；
- topic 级导航；
- 递归摘要压缩；
- 跨历史关联；
- 局部下钻能力。

但最关键的改造是：

1. **日期是物理 index，任务/目标是逻辑 index。**
2. **tree 是默认检索路径，graph edge 是增强路径，不要一开始全连接。**
3. **每个 summary/edge 都要有 source evidence。**
4. **要把 temporal validity 和 supersession 当作一等字段。**
5. **要区分 semantic / episodic / procedural / artifact memory。**
6. **要用 metrics 证明它比普通 summary/RAG 更省 token、更准、更快。**

如果要落地，最小可行版本应该先实现：

- **agentmemory-style hook capture**：自动记录 user instruction、tool result、test output、artifact path、blocker、decision；
- **daily raw archive + high-level topic tree**：日期做物理 index，topic 做可读导航；
- **PageIndex-style evidence fetch**：summary 默认不带全文，命中后按 source span 下钻；
- **Graphiti-style temporal validity**：decision/procedure/constraint 支持 supersede 和 stale warning；
- **cross-day top-K topic linking**：只连候选强边，避免 full pairwise hairball；
- **precision/performance/token dashboard**：同时看 Precision@K、faithfulness、p95 retrieval latency、background LLM tokens、retrieved token efficiency。

在这个基础上，再逐步加入 PageIndex-style tree-search tools、agentmemory-style consolidation/temporal graph、Graphiti-style temporal KG、A-MEM-style linked notes、GraphRAG-style global reports、Letta-style pinned core memory。

---

## 12. 参考来源

1. Graphiti GitHub — temporal context graph engine for agents: https://github.com/getzep/graphiti
2. Zep paper — temporal knowledge graph architecture for agent memory: https://arxiv.org/abs/2501.13956
3. Graphiti blog — temporal knowledge graphs for agentic apps: https://blog.getzep.com/graphiti-knowledge-graphs-for-agents/
4. Microsoft GraphRAG indexing overview: https://github.com/microsoft/graphrag/blob/main/docs/index/overview.md
5. Microsoft GraphRAG query overview: https://microsoft.github.io/graphrag/query/overview/
6. Microsoft Research GraphRAG dynamic community selection: https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/
7. RAPTOR paper: https://arxiv.org/abs/2401.18059
8. RAPTOR OpenReview PDF: https://openreview.net/pdf?id=GN921JHCRw
9. RAPTOR code: https://github.com/parthsarthi03/raptor
10. A-MEM GitHub: https://github.com/agiresearch/A-mem
11. A-MEM paper: https://arxiv.org/abs/2502.12110
12. A-MEM evaluation code: https://github.com/WujiangXu/AgenticMemory
13. Mem0 platform overview: https://docs.mem0.ai/platform/overview
14. Mem0 OSS migration to new memory algorithm: https://docs.mem0.ai/migration/oss-v2-to-v3
15. Mem0 paper: https://arxiv.org/abs/2504.19413
16. LangMem GitHub: https://github.com/langchain-ai/langmem
17. LangMem concepts: https://langchain-ai.github.io/langmem/concepts/conceptual_guide/
18. LangGraph persistence docs: https://docs.langchain.com/oss/python/langgraph/persistence
19. Letta memory blocks: https://docs.letta.com/guides/core-concepts/memory/memory-blocks/
20. Letta archival memory: https://docs.letta.com/guides/core-concepts/memory/archival-memory/
21. Letta context hierarchy: https://docs.letta.com/guides/core-concepts/memory/context-hierarchy
22. Letta MemGPT architecture: https://docs.letta.com/guides/agents/architectures/memgpt
23. LightRAG project site: https://lightrag.github.io/
24. LightRAG paper: https://arxiv.org/abs/2410.05779
25. LightRAG GitHub: https://github.com/HKUDS/LightRAG
26. PageIndex GitHub README: https://github.com/VectifyAI/PageIndex
27. PageIndex client implementation: https://github.com/VectifyAI/PageIndex/blob/main/pageindex/client.py
28. PageIndex tree builder implementation: https://github.com/VectifyAI/PageIndex/blob/main/pageindex/page_index.py
29. PageIndex retrieval helpers: https://github.com/VectifyAI/PageIndex/blob/main/pageindex/retrieve.py
30. PageIndex agentic vectorless RAG demo: https://github.com/VectifyAI/PageIndex/blob/main/examples/agentic_vectorless_rag_demo.py
31. agentmemory GitHub README: https://github.com/rohitg00/agentmemory
32. agentmemory package metadata: https://github.com/rohitg00/agentmemory/blob/main/package.json
33. agentmemory core types: https://github.com/rohitg00/agentmemory/blob/main/src/types.ts
34. agentmemory observe pipeline: https://github.com/rohitg00/agentmemory/blob/main/src/functions/observe.ts
35. agentmemory compression pipeline: https://github.com/rohitg00/agentmemory/blob/main/src/functions/compress.ts
36. agentmemory consolidation pipeline: https://github.com/rohitg00/agentmemory/blob/main/src/functions/consolidate.ts
37. agentmemory graph extraction/query: https://github.com/rohitg00/agentmemory/blob/main/src/functions/graph.ts
38. agentmemory temporal graph: https://github.com/rohitg00/agentmemory/blob/main/src/functions/temporal-graph.ts
39. agentmemory graph retrieval: https://github.com/rohitg00/agentmemory/blob/main/src/functions/graph-retrieval.ts
40. agentmemory smart search: https://github.com/rohitg00/agentmemory/blob/main/src/functions/smart-search.ts
