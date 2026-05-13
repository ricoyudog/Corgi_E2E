---
type: research
created: 2026-05-13
updated: 2026-05-13
status: draft-for-implementation
scope: precision performance token tradeoff for long-session agent memory
sources_reviewed: 15
source_note: "Extends wiki/research/2026-05-13/memory-graph-long-session-agent-memory.md"
---

# Memory Graph 方案的 Precision / Performance / Token 使用方式对比

> 本文是对 `wiki/research/2026-05-13/memory-graph-long-session-agent-memory.md` 的补充，不重新讨论“是否要做 memory graph”，而是专门比较它提到的系统在 **precision、performance、Token 使用方式** 三个维度上的工程取舍，并给出 THTG（Temporal Hierarchical Topic Graph）的可落地推荐。

## 0. 结论摘要

如果目标是 **coding / research agent 的长 session memory**，不要把“图越复杂越好”当目标。更稳的设计是：

1. **Precision 优先**：用 **PageIndex-style structure-first evidence fetch** 控制误召回；用 **Graphiti/Zep-style temporal validity + provenance** 控制 stale memory；用 **agentmemory-style BM25/vector/graph 混合检索** 处理代码路径、错误串、issue id、commit hash 这类精确符号。
2. **Performance 优先**：hot path 只做 raw observation + metadata + cheap fingerprint；session/day end 再做 compression、topic induction、candidate edge；GraphRAG/RAPTOR 这类重型 batch summary 只适合周期性 global report，不适合每个 turn 或每个小任务实时重建。
3. **Token 优先**：prompt 默认只放 pinned invariants、current task summary、top topic summary；命中后才展开 subtopic；只有需要 proof/debug/冲突判定时才 fetch EvidenceLeaf。必须把 **前台注入 Token** 和 **后台 extraction/summarization Token** 分开记账。
4. **最佳 MVP 组合**：`agentmemory hooks + THTG day/task/topic tree + PageIndex evidence fetch + Graphiti temporal fields + LightRAG/Mem0-style lightweight hybrid retrieval`。
5. **不推荐的 MVP 组合**：全量 pairwise topic edges、全量 GraphRAG community report、每条 memory add 都全历史 LLM re-link、把所有 pinned memory 永久放 prompt。

## 1. 对比对象与证据口径

原始文件明确提到的对象包括：Graphiti/Zep、Microsoft GraphRAG、RAPTOR、A-MEM、Mem0、LangMem/LangGraph、Letta/MemGPT、LightRAG、PageIndex、agentmemory。本文继续沿用这些对象。

为了避免 unsupported vendor claim，下面统一用两种标记：

- **[公开证据]**：来自论文、官方文档、官方 README 或官方博客的直接主张或数字。
- **[架构推断]**：基于系统架构对 long-session coding-agent memory 场景的判断；不能当作该项目自己的 benchmark 声明。

本文的 precision 不是单纯 Recall@K，而是：

```text
precision = selected memories are relevant
          + source-supported / evidence-backed
          + currently valid / not superseded
          + useful for the current task boundary
```

本文的 performance 拆成三段：

```text
performance = hot_path_write_latency
            + background_build_or_maintenance_cost
            + query_context_assembly_latency
```

本文的 Token 使用也拆成两段：

```text
foreground_tokens = tokens actually inserted into the agent prompt
background_tokens = tokens spent on extraction, summarization, reranking, graph/link construction
```

## 2. 横向决策表

| 系统 | Precision / faithfulness | Performance / latency | Token 使用方式 | 证据强度 | 对 THTG 的推荐用法 |
|---|---|---|---|---|---|
| Graphiti / Zep | **动态事实 precision 强**：fact 有 temporal validity，derived fact 可追溯 episode，适合避免旧结论污染当前回答。topic 可读导航不如 tree。 | **增量优于 batch**：Graphiti 声称无需全量 graph recomputation；Zep 托管侧声称 sub-200ms retrieval，但自建 Graphiti 性能依赖图数据库、全文索引、LLM extraction 并发。 | Query token 可低，因为返回 structured context；后台 token 主要花在 episode→entity/fact extraction、summary update、embedding。 | [公开证据] Graphiti README；Zep 指标是厂商/项目声明。 | 作为 **temporal truth layer**：`valid_from/valid_to/superseded_by/source_episode_id`。不要用它替代 day/task/topic tree。 |
| Microsoft GraphRAG | **global synthesis 强**：community reports 适合跨文档/跨 topic 总结；local precision 依赖 evidence drilldown。风险是 report summary 无 raw span 时会产生 faithfulness gap。 | **indexing 重**：entity/relationship extraction、community detection、report generation 都偏离线；dynamic community selection 可降低 global query map-reduce 成本。 | Token 重心在 indexing summaries 和 global search map-reduce。动态筛选通过先 rating/pruning 减少进入 map-reduce 的 reports。 | [公开证据] Microsoft Research blog 报告 dynamic level-1 在 AP News 50 global questions 上平均 token cost -77%，质量接近 static baseline。 | 只做 weekly/monthly/global report；不要作为 daily resume 的默认检索路径。 |
| RAPTOR | **多层摘要问题 precision 中高**：recursive summary tree 对复杂、多跳 QA 有帮助；但 summary node 如果没有 source span，压缩错误会层层放大。 | **batch 构树成本中高，增量弱**：chunk embedding、clustering、recursive summarization 更适合后台。query 可控。 | 用后台 summarization token 换前台少读 raw chunks；高层 summary 省 prompt token，但必须保留 evidence fallback。 | [公开证据] RAPTOR paper 在 QuALITY 上报告 GPT-4+RAPTOR 比此前最好结果高 20% absolute accuracy。 | 借它做 topic recursion 的算法参考；每个 summary node 必须带 `source_spans/confidence`。 |
| PageIndex | **evidence precision 强**：structure-first/tree search 避免纯向量“相似但不相关”；可追踪到 page/section。缺 temporal/conflict 语义。 | **无 vector DB 但 query 可能多步**：先读小 TOC/tree，再按需下钻；index build 仍可能用 LLM/OCR/tree construction。 | 核心是 **structure tokens first, raw content later**：先把极少结构放进 prompt，命中才取原文。 | [公开证据] README 描述 vectorless tree search、traceability，并给出 FinanceBench 98.7% 厂商案例。 | THTG 默认查询路径应 PageIndex 化：day/task/topic tree → subtopic → EvidenceLeaf。 |
| A-MEM | **link quality 决定 precision**：agentic note + dynamic link 能提升经验复用；弱 link/tag 漂移会形成 graph hairball，稀释 Precision@K。 | **写入成本随历史规模上升**：每条 memory add 可能触发历史相似 memory 分析、link、evolution；必须 candidate prefilter。 | 后台 token 花在 note 生成、link discovery、旧 note 更新；前台只带 top linked notes 时可省 token。 | [公开证据] A-MEM paper 说明 Zettelkasten-style dynamic indexing/linking/evolution。 | 只吸收 atomic note + meaningful link，不开放无限自由 link；设置 edge budget、TTL、decay。 |
| Mem0 | **生产 memory layer precision 强于 naive full-context baseline**：selective extraction + graph variant 覆盖 single-hop/temporal/multi-hop/open-domain；细粒度 evidence invalidation 仍要自己设计。 | **公开 latency/cost 指标强**：论文相对 full-context 报告 p95 latency -91%；平台托管隐藏了 infra tuning，但自建需看 vector/graph/rerank 选型。 | 用 persistent memory 替代 full-context stuffing；Token savings 来自只取 relevant memory item，而不是无限总结。 | [公开证据] Mem0 paper 报告相对 OpenAI memory LLM-as-a-Judge +26%，graph variant overall +约2%，token cost >90% savings。 | 作为 ROI benchmark 和 managed-memory baseline；THTG 要复制它的评估维度，而不是只复制 API。 |
| agentmemory | **最贴近 coding-agent precision**：hook capture、RawObservation→CompressedObservation→Memory、BM25/vector/graph RRF；BM25 对文件路径、错误串、命令输出特别关键。 | **hot path 轻、session-end 重**：hook 写 raw observation，Stop/SessionEnd 后压缩、KG extraction、reflection；SQLite/local embedding 可降低 infra 延迟。 | compact-first：下一 session 注入少量 compressed context；README 还宣称 token-budgeted injection。 | [公开证据] README 报告 LongMemEval-S R@5 95.2%、R@10 98.6%、MRR 88.2%，token 年成本从 full context 19.5M+ 降到约 170K。需视为项目自报。 | THTG coding-agent MVP 的主干：hooks、exact retrieval fallback、budgeted injection、session-end consolidation。 |
| LangMem / LangGraph | **precision 取决于 schema**：semantic/episodic/procedural taxonomy 清晰；过度 extraction 会降 precision，过少 extraction 会降 recall。LangGraph checkpoint 更偏 execution state precision。 | **可控但要应用自己设计**：hot path vs background memory formation 可选；checkpoint 恢复快，memory store/index 质量另算。 | Token 花在 extraction/update prompt 和 runtime retrieved memories；优点是 namespace、filter、更新时机可控。 | [公开证据] LangMem docs 明确 memory type taxonomy 和 over/under-extraction tradeoff；LangGraph docs说明 thread/checkpoint/pending writes。 | 借 taxonomy 和 state persistence；THTG 节点必须区分 semantic/episodic/procedural/artifact。 |
| Letta / MemGPT | **core memory precision 高，archival recall 高**：always-visible memory blocks 适合身份、偏好、硬约束；archival search 适合长尾。风险是 self-editing/pinned stale memory。 | **core memory 快但占上下文**；archival memory 需要 tool search/fetch，增加 agent step latency。 | 典型策略是 core memory 常驻 prompt，archival memory 按需 search/fetch；本质是 prompt-resident vs tool-resident 的预算分层。 | [公开证据] Letta docs 明确 memory block、file、archival memory、external DB/MCP 等 context hierarchy。 | THTG 需要极小 pinned invariant/procedural block，但要有 expiry/audit/supersede，不能永久常驻所有规则。 |
| LightRAG | **中高 precision，适合高低层结合**：graph + vector 同时覆盖 entity/relation 和 text units；不是 agent temporal memory，需补 provenance/staleness。 | **比重型 GraphRAG 轻**：paper 强调 simple/fast、dual-level retrieval、incremental update；实际依赖 LLM extraction、embedding、graph index。 | 通过 low/high dual-level retrieval 减少不必要上下文；后台仍要为 extraction/indexing 付 token。 | [公开证据] LightRAG paper abstract 报告 accuracy/efficiency improvement，并强调 incremental update。 | 作为轻量 graph-RAG baseline；补上 session/task schema、temporal validity、source-backed tree。 |

## 3. 三个维度下的排序

### 3.1 Precision-first 排序

1. **PageIndex + Graphiti/Zep + agentmemory**：最适合 coding-agent 长 session。PageIndex 保证“先结构后证据”，Graphiti/Zep 解决 stale/supersede，agentmemory 解决 exact symbol retrieval。
2. **Mem0 + LightRAG**：适合做 production/managed 或轻量 hybrid baseline，但 THTG 还要加 source span 和 temporal invalidation。
3. **RAPTOR + GraphRAG**：全局摘要能力强，但如果没有 EvidenceLeaf，会让 summary error 变成高层事实。
4. **A-MEM**：适合经验复用，但要严控 weak links。
5. **Letta / LangMem**：提供 memory 分类和 context hierarchy，但 precision 主要由应用层 schema、retrieval policy 和 evaluator 决定。

**Precision 的关键不是 Recall@K，而是 Faithfulness@K。** 对 coding agent 来说，错误召回一个已失效用户约束、旧分支结论或过期测试结果，比漏掉一个普通背景事实更危险。

推荐指标：

```text
retrieval_precision_at_k = relevant_selected_memories / selected_memories
source_supported_rate = source_supported_claims / memory_based_claims
stale_pollution_rate = answers_using_superseded_memory / answers_using_memory
exact_artifact_hit_rate = correct_file_or_error_or_issue_hits / exact_artifact_queries
```

### 3.2 Performance-first 排序

1. **agentmemory-style hooks + session-end consolidation**：最适合 coding-agent lifecycle；前台写 raw，后台压缩。
2. **Graphiti/Zep incremental graph**：适合动态事实，但自建需要图数据库、全文索引、structured extraction 并发治理。
3. **LightRAG / Mem0**：一个偏轻量图检索，一个偏托管 memory layer；都比全量 GraphRAG 更适合持续写入。
4. **PageIndex**：query 前可只读 tree，但 index build 仍可能依赖 LLM/OCR/tree construction；适合 evidence fetch，不一定适合每 turn 写入。
5. **RAPTOR / GraphRAG**：更适合 offline batch 或 periodic report。
6. **A-MEM**：如果每条新 memory 都全历史 agentic linking，写入成本会快速上升。
7. **Letta core memory**：query 快，因为就在 prompt 里；但性能收益是用上下文窗口和 stale 风险换来的。

推荐性能策略：

```text
hot path:
  append RawObservation(id, timestamp, repo, branch, task_id, artifact_refs, exact_terms)
  update cheap inverted index / fingerprint

background:
  compress observations
  induce day/task/topic tree
  generate top-K edge candidates
  verify only high-salience edges
  promote stable procedural memory to tiny pinned block

query:
  classify intent
  retrieve top topics with filters
  expand typed edges under budget
  fetch evidence only when needed
```

### 3.3 Token-first 排序

1. **PageIndex-style structure-first retrieval**：先给 LLM 小树，不给原文；命中后再 fetch evidence。
2. **Letta-style context hierarchy**：少量 core memory 常驻，大量 archival memory 工具化。
3. **agentmemory compact-first / budgeted injection**：把多 session 经验压成 budgeted context，而不是无限增长 MEMORY.md。
4. **GraphRAG dynamic community selection**：global query 场景可通过 pruning reports 显著减 token；但 indexing/report 生成 token 仍要记账。
5. **Mem0 selective memory**：论文显示相对 full context 有大幅 token savings；THTG 可借鉴“只抽取 salient memory item”。
6. **RAPTOR**：用后台 summary token 换前台 query token；越高层越省，但必须下钻校验。
7. **A-MEM / LightRAG / Graphiti**：token 消耗多在 extraction、linking、fact creation、embedding/rerank；query token 可以低，但后台成本不能隐藏。

推荐 Token 记账：

```text
full_context_tokens_baseline
foreground_retrieved_tokens
background_extraction_tokens
background_summary_tokens
background_edge_verification_tokens
background_rerank_tokens
useful_memory_tokens
useless_memory_tokens

token_savings_ratio = 1 - foreground_retrieved_tokens / full_context_tokens_baseline
true_token_roi = task_success_delta / (foreground_tokens + background_tokens)
token_precision = useful_memory_tokens / foreground_retrieved_tokens
```

## 4. THTG 的 practical recommendation

### 4.1 MVP 不做什么

不要在 MVP 里做：

- 对同一天所有 topics 两两 LLM 建边；
- 每次 query 都跑 GraphRAG global map-reduce；
- 每条 memory add 都让 LLM 读取全历史 notes；
- 把所有 user preference / procedural lesson 永久塞进 prompt；
- 只存 summary，不存 EvidenceLeaf；
- 只看最终 prompt token，不统计后台 construction token。

### 4.2 MVP 应该怎么做

建议的 MVP 数据流：

```mermaid
flowchart TD
  Hook[Agent hooks / tool outputs / user messages] --> Raw[RawObservation]
  Raw --> Exact[Exact indexes: path/error/issue/command]
  Raw --> Back[Background compression]
  Back --> Topic[Day + Task + Topic tree]
  Topic --> Evidence[EvidenceLeaf source spans]
  Topic --> Candidate[Top-K cross-day candidates]
  Candidate --> Edge[Verified typed edges]
  Edge --> Retrieve[Budgeted retrieval]
  Exact --> Retrieve
  Evidence --> Retrieve
  Retrieve --> Prompt[Prompt context assembly]
```

核心 schema 字段：

```json
{
  "memory_id": "topic:2026-05-13:memory-graph-tradeoff",
  "kind": "episodic|semantic|procedural|artifact|decision|blocker",
  "task_id": "research-memory-graph",
  "repo": "Corgi_E2E",
  "summary_256": "...",
  "source_spans": ["wiki/research/2026-05-13/memory-graph-long-session-agent-memory.md#6.4"],
  "exact_terms": ["Precision@K", "p95 latency", "token_savings_ratio"],
  "valid_from": "2026-05-13T00:00:00+08:00",
  "valid_to": null,
  "superseded_by": null,
  "confidence": 0.82,
  "retrieval_budget_hint": {
    "default_tokens": 128,
    "evidence_tokens": 512,
    "only_fetch_evidence_when": ["debug", "audit", "conflict", "proof_required"]
  }
}
```

### 4.3 默认 query policy

```text
if query asks for current constraints/procedure:
  read tiny pinned block + active task summary
  filter out superseded memory

if query asks "why did we decide X":
  retrieve decision topic
  fetch direct EvidenceLeaf
  include supersession chain

if query asks for exact code artifact/error:
  use exact index first
  then hybrid retrieval

if query asks for global recap:
  use high-level topic summaries
  optionally use GraphRAG-style periodic reports

if query asks for proof/review/audit:
  do not answer from summary alone
  fetch evidence spans and commands
```

## 5. 关键 tradeoff 图

```text
High precision path:
  PageIndex evidence fetch
  + Graphiti temporal invalidation
  + agentmemory exact retrieval
  = lower hallucinated/stale memory risk, moderate background cost

High performance path:
  raw hook append
  + background consolidation
  + top-K candidate edges
  = low hot-path latency, delayed graph richness

Low token path:
  pinned tiny core
  + tree summary first
  + evidence on demand
  + track useful_memory_tokens
  = lower prompt bloat, requires disciplined retrieval policy
```

## 6. Decision matrix

分数是对 **THTG 场景** 的工程判断，不是各项目官方排名：5 = 最适合，1 = 最弱。

| 系统 | Precision | Performance | Token efficiency | Coding-agent fit | 主要风险 |
|---|---:|---:|---:|---:|---|
| Graphiti/Zep | 5 | 4 | 4 | 4 | infra/ontology/structured extraction complexity |
| GraphRAG | 4 | 2 | 3 | 2 | batch 重、global query 成本、summary faithfulness |
| RAPTOR | 4 | 3 | 4 | 3 | incremental update 弱、无 temporal validity |
| PageIndex | 5 | 3 | 5 | 4 | 多步 tree search latency、无 agent memory schema |
| A-MEM | 3 | 2 | 3 | 3 | weak link hairball、tag drift、write amplification |
| Mem0 | 4 | 4 | 5 | 3 | managed/black-box、evidence invalidation 需额外设计 |
| agentmemory | 5 | 4 | 5 | 5 | README 自报指标需独立复测、hook 隐私治理 |
| LangMem/LangGraph | 3 | 4 | 3 | 4 | 质量取决于应用 schema 和 retrieval policy |
| Letta/MemGPT | 4 | 3 | 4 | 3 | pinned memory stale、runtime lock-in、archival tool latency |
| LightRAG | 4 | 4 | 4 | 3 | 文档 RAG 偏向，需补 session/task/temporal schema |

## 7. 最终推荐

THTG 的下一步应该不是再做一个“更完整的 graph”，而是做一套能量化的 **memory context governor**：

1. **写入 governor**：决定哪些 observation 进入 raw log，哪些进入 compressed memory，哪些提升为 procedural/pinned memory。
2. **检索 governor**：决定 query 走 exact、tree、hybrid、graph expansion、global report 中哪条路。
3. **Token governor**：对 foreground/background token 分开计费，并记录每条 memory 的 `why_selected` 与 `usefulness_after_answer`。
4. **Precision governor**：检查 source support、supersession chain、stale pollution 和 exact artifact hit。
5. **Performance governor**：把 p50/p95 hot-path write、background build、query assembly 分开看。

推荐优先级：

```text
P0: agentmemory-style hook capture + exact indexes
P1: PageIndex-style day/task/topic tree + EvidenceLeaf
P2: Graphiti-style temporal validity / supersession
P3: budgeted context assembly + useful_memory_tokens metric
P4: LightRAG/Mem0-style hybrid ranking
P5: GraphRAG-style periodic global reports
P6: A-MEM-style dynamic note links under edge budget
```

如果只能选三件事先做：

1. **不要让 summary 单独回答**：任何重要 claim 都能 fetch 到 EvidenceLeaf。
2. **不要让旧 memory 永久有效**：decision/procedure/constraint 必须支持 supersede。
3. **不要只报 token savings**：同时报 precision、stale pollution、p95 retrieval latency 和 background token。

## 8. 来源 / Sources

### Local source

- `wiki/research/2026-05-13/memory-graph-long-session-agent-memory.md` — 原始长 session memory graph 调研，列出 Graphiti/Zep、GraphRAG、RAPTOR、A-MEM、Mem0、LangMem/LangGraph、Letta/MemGPT、LightRAG、PageIndex、agentmemory，并已有初版横向对比。

### External sources

1. Graphiti GitHub README — temporal context graph, provenance, incremental updates, hybrid retrieval: https://github.com/getzep/graphiti
2. Microsoft GraphRAG indexing overview: https://microsoft.github.io/graphrag/index/overview/
3. Microsoft GraphRAG query overview: https://microsoft.github.io/graphrag/query/overview/
4. Microsoft Research GraphRAG dynamic community selection: https://www.microsoft.com/en-us/research/blog/graphrag-improving-global-search-via-dynamic-community-selection/
5. RAPTOR paper: https://arxiv.org/abs/2401.18059
6. A-MEM paper: https://arxiv.org/abs/2502.12110
7. Mem0 platform overview: https://docs.mem0.ai/platform/overview
8. Mem0 paper: https://arxiv.org/abs/2504.19413
9. agentmemory GitHub README: https://github.com/rohitg00/agentmemory
10. LangMem conceptual guide: https://langchain-ai.github.io/langmem/concepts/conceptual_guide/
11. LangGraph persistence docs: https://docs.langchain.com/oss/python/langgraph/persistence
12. Letta memory blocks docs: https://docs.letta.com/guides/core-concepts/memory/memory-blocks/
13. Letta context hierarchy docs: https://docs.letta.com/guides/core-concepts/memory/context-hierarchy
14. LightRAG paper: https://arxiv.org/abs/2410.05779
15. PageIndex GitHub README: https://github.com/VectifyAI/PageIndex
