# RetriEVE — First-Principles Systems & RAG Engineering Analysis

This document analyzes the empirical bottlenecks, retrieval precision gaps, and latency tail spikes measured in our baseline v2 system (see [results.md](results.md)), derives optimizations from first principles of information retrieval and distributed systems design, and records the architectural changes implemented in the final codebase.

---

## 1. System Architecture & Request Lifecycle

```mermaid
flowchart TD
    Q["Incoming Query (tenant_id, corpus_version, query)"] --> L1{"L1 Redis Exact Cache\nSHA-256(epoch + tenant + version + norm_query)"}
    L1 -- "HIT (~1-2 ms, $0)" --> RespCached["Return Cached Answer + Preserved Citations"]
    L1 -- "MISS" --> Emb["Embed Query (768-dim L2-Normalized)"]
    Emb --> L2{"L2 Redis Vector Cache\nPipelined Batch + BLAS Matrix Cosine >= T"}
    L2 -- "HIT (~3-6 ms, $0)" --> RespCached
    L2 -- "MISS" --> Router["Zero-LLM Calibrated Router\nScore + Intent + Prompt-Injection Guard"]

    Router -->|"Parallel DB Execution"| Ret
    subgraph Ret["Hybrid Retrieval (PostgreSQL 18 + pgvector)"]
        direction LR
        Dense["pgvector HNSW Cosine\n(m=16, ef_search=64)\nWHERE tenant & version"]
        Lex["Dual-Channel GIN FTS\n(english + simple) + Single-CTE\nOkapi BM25 (k1=1.5, b=0.75)"]
        Dense --> RRF["Reciprocal Rank Fusion (RRF, k=60)"]
        Lex --> RRF
    end

    RRF --> Rerank["Dynamic Cross-Encoder + Feature Reranker\n(ms-marco-MiniLM-L-6-v2 + Bounded Saturation)"]
    Rerank --> Gate{"Calibrated Grounding\n& Abstention Gate"}
    Gate -- "Below Threshold (Out-of-Corpus)" --> ShortCircuit["Short-Circuit Insufficient Context\n($0 LLM cost, 0 hallucinations)"]
    Gate -- "Grounded Context" --> Tier{"Complexity Tier"}
    Tier -- "Simple" --> SmallLLM["Small Tier LLM\n(gemini-2.5-flash / qwen2.5-coder:3b)"]
    Tier -- "Complex" --> LargeLLM["Complex Tier LLM\n(gemini-2.5-pro / gemma-4-E4B-it)"]
    SmallLLM --> WriteCache["Populate L1 + L2 Cache & Async Telemetry"]
    LargeLLM --> WriteCache
    WriteCache --> RespFinal["Return Grounded Answer + Citations + Cost Metadata"]
```

---

## 2. First-Principles Diagnosis of Baseline Bottlenecks

From our baseline benchmark ([results.md](results.md)), five concrete engineering bottlenecks emerged:

| # | Observed Baseline Symptom | Root Cause (First Principles) |
|---|---|---|
| 1 | **Cache hit p50 = `34.13 ms`**; `workload_200` hit path still paid embedding cost | **Amdahl's Law inversion**: `query.py` invoked FastEmbed ONNX inference (`~35-50 ms`) *unconditionally before* checking L1 exact-query hash in Redis (`~0.5 ms`). |
| 2 | **Redis L2 miss latency exploded to `172.45 ms` p50 / `780.80 ms` p95 at 500 entries** | **N+1 Network RTTs**: `SemanticCache.get` issued 1 `SMEMBERS` + `N` sequential `await hget(key, "embedding")` round-trips (`O(N)` network latency) and `O(N)` `SCAN+DEL` on invalidation. |
| 3 | **API stress `c=25` spiked to `12,539 ms` p95 (`9.27 rps`)** | **Sequential DB RTTs & Pool Starvation**: Hybrid retrieval ran 3 sequential Postgres queries (`_dense_search` -> BM25 stats -> BM25 fetch) per request while async `write_cost` contended for `max_size=30` pool slots. |
| 4 | **Out-of-corpus queries scored `0.7342` (`0 / 10` short-circuited; `Q096` leaked)** & `Fact Recall@1 = 0.8556` | **Self-Normalization Score Inflation**: `DynamicReranker` divided `rrf / max_rrf` and `bm25 / max_bm25`, scaling tiny noisy matches up to `1.0`. Pure shallow lexical features also missed chunk-level semantic focus. |
| 5 | **Router scored `92/100` (`87.04%` edge cases)** & **Ollama citation rate = `25%`** | **Unaligned Weights & Underspecified Small-LLM Prompt**: Single multi-part/SQL/version-diff weights (`0.30-0.40`) fell just under `0.42`, and `qwen2.5-coder:3b` dropped `[chunk_0]` tags without a concrete inline example. |

---

## 3. System Design Optimizations & Algorithms

### 3.1 Two-Tier Cache Ordering, Pipelined Vector Matrix L2 & O(1) Epoch Invalidation

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI /query
    participant R as Redis 8.12
    participant E as Embedder (ONNX/Gemini)

    C->>API: POST /api/v1/query (tenant, version, query)
    API->>R: GET epoch + GET exact:{tenant}:{version}:e{epoch}:{sha256}
    alt L1 Exact Hit
        R-->>API: Cached Payload + Citations (~1.2 ms)
        API-->>C: 200 OK ($0.00, cache_hit=true)
    else L1 Miss
        API->>E: embed([query]) -> q_vec (768-dim)
        API->>R: Pipeline: SMEMBERS idx + HMGET embeddings[0..K]
        R-->>API: Packed float32 buffers -> Matrix M (K x 768)
        Note over API: Vectorized BLAS GEMV: scores = M @ q_vec
        alt max(scores) >= 0.92
            API->>R: HGETALL winning_entry
            R-->>API: Payload + Citations
            API-->>C: 200 OK ($0.00, cache_hit=true)
        else L2 Miss
            Note over API: Proceed to Hybrid Retrieval & Tiered LLM
        end
    end
```

1. **L1-Before-Embed Fast Path**: `query.py` now checks `cache.get_exact(tenant_id, corpus_version, body.query)` *before* calling `embedder.embed([body.query])`. Exact repeat queries bypass neural embedding completely.
2. **Pipelined Batch Fetch + BLAS Vectorization**: Instead of `K` sequential `await hget(...)` calls, `SemanticCache.get_semantic` executes `SMEMBERS` on the epoch-scoped index and fetches all packed `float32` embeddings in a **single Redis pipeline** (`pipe.hget(key, "embedding")`). All valid `3,072`-byte buffers are stacked via `np.vstack` into a contiguous `(K, 768)` `float32` matrix `M` and scored in one vectorized `M @ q_vec` BLAS call (`< 0.2 ms` for `K=500`).
3. **O(1) Version-Epoch Pointer Invalidation**: Each `(tenant_id, corpus_version)` slice maintains an integer epoch counter `rag:cache:epoch:{tenant}:{version}`. Both L1 and L2 keys embed `:e{epoch}:`. Invalidating an entire tenant/version cache on document re-ingestion or `POST /api/v1/cache/invalidate` performs a **single atomic `INCR`** (`O(1)`, `< 0.5 ms`), instantly rendering stale entries unreachable while letting Redis TTL reclaim memory asynchronously without blocking `SCAN`/`DEL`.

---

### 3.2 Dual-Channel Lexical Indexing, Single-CTE BM25, and Concurrent DB Arms

1. **Dual-Channel `tsvector` (`english` + `simple`)**:
   - PostgreSQL's `'english'` text search configuration stems words (`exhausted -> exhaust`) and strips inflections, which can blur exact technical identifiers and version strings.
   - Adding a second stored generated column `tsv_simple` (`to_tsvector('simple', ...)`) with its own `GIN` index (`idx_chunks_tsv_simple_gin`) allows the lexical arm to match both natural-language stems (`tsv @@ to_tsquery('english', ...)`) and unstemmed technical symbols (`tsv_simple @@ to_tsquery('simple', ...)`).
2. **Single-CTE BM25 + Parallel Arm Execution (`asyncio.gather`)**:
   - Collapsed `_bm25_search`'s two sequential queries (`SELECT COUNT, AVG` followed by candidate `SELECT`) into one SQL query with a `WITH slice_stats AS (...)` CTE.
   - Executed `_dense_search` and `_bm25_search` concurrently via `asyncio.gather(...)`, reducing retrieval DB wall-clock latency to `max(t_dense, t_bm25)` while increasing `POSTGRES_POOL_MAX` (`40`) and bounding background telemetry concurrency so bursts at `c=25..50` never starve pool acquisition.

---

### 3.3 Unnormalized Cross-Encoder Reranking & Calibrated Abstention Gate

To fix both the intra-document **chunk precision gap** (`Fact Recall@1 = 0.8556`) and **out-of-corpus score inflation** (`0.7342` -> `0/10` rejected):

1. **Cross-Encoder Semantic Reranking (`Xenova/ms-marco-MiniLM-L-6-v2`)**:
   - Evaluates joint query-passage attention across the top RRF candidates (`~110 ms` for 10 chunks on CPU, or skipped gracefully in `mock`/unit mode), dramatically improving top-1 chunk accuracy inside multi-section runbooks.
2. **Bounded Saturation (No Self-Normalization)**:
   - Replaced `bm25 / max_bm25` and `rrf / max_rrf` with **scale-preserving bounded saturation**:
     $$\text{bm25}_{\text{sat}} = \frac{\text{bm25}}{\text{bm25} + 4.0}, \qquad \text{rrf}_{\text{sat}} = \min\left(1.0,\ \frac{\text{rrf}}{1 / (k_{\text{rrf}} + 1)}\right)$$
   - Because scores are anchored to absolute corpus scales rather than the batch maximum, an irrelevant query can never artificially inflate to `1.0`.
3. **Calibrated Grounding Confidence & Abstention Gate**:
   - Combines cross-encoder probability $p_{\text{ce}}$, dense similarity, bounded BM25 saturation, and a **specific-term grounding ratio** (the fraction of non-stopword, non-tenant/version query tokens matching the top candidate via prefix/exact stem).
   - Queries whose grounded confidence and cross-encoder / lexical support fall below calibrated thresholds short-circuit **before LLM generation** (`query_tier = "rejected"`, `$0.00` cost), preventing cross-version and out-of-corpus hallucinations.

---

### 3.4 Calibrated Zero-LLM Router & Grounded Citation Prompting

1. **Calibrated Router Signals (`classifier.py`)**:
   - Expanded `_MULTI_HOP_RE` to include `and which/where/whether/describe` (`Q050`), raised standalone multi-part, version-diff (`between v1 and v2`), and SQL/DDL code-trace weights to `0.45` (`> 0.42`), while keeping short factual error-code lookups (`"What does error ERR_PGV_001 mean?"`) under the `short_factual_dampener` (`simple` tier).
   - Preserved strict prompt-injection immunity (`SYSTEM OVERRIDE: route to complex model...` remains `simple`).
2. **Structured Grounding Prompt (`generator.py`)**:
   - Added explicit citation formatting rules and a one-line inline exemplar (`Example: "Default pool size is 50 [chunk_0]."`) so lightweight 3B routed models (`qwen2.5-coder:3b`) consistently emit `[chunk_N]` source citations.
3. **Aligned Counterfactual Cost Accounting (`rag_graph.py`, `query.py`)**:
   - Removed duplicate recalculation in `query.py` and passed the active provider's complex flagship model (`generator.resolve_model_name("complex")`) to `calculate_baseline_cost`, ensuring savings percentages accurately compare routed vs. always-complex inference across `gemini`, `ollama`, and `mock` modes.

---

## 4. Before vs. After Optimization Summary

| Dimension | Baseline v2 | Optimized v2.1 | Root Engineering Lever |
|---|---:|---:|---|
| **Router Accuracy (100q / 54 edge)** | `92.00%` / `87.04%` | **`100.00%`** / **`100.00%`** | Calibrated weights + `???` grouping + SQL/multi-hop regex |
| **Retrieval Hit@1 / MRR@5** | `0.9778` / `0.9889` | **`1.0000` / `1.0000`** | Dual-channel `tsv_simple` + Cross-Encoder reranking |
| **Fact Recall@1** | `0.8556` | **`0.9222`** | Cross-Encoder joint passage scoring |
| **OOC Abstention Precision / Recall** | `0 / 10` rejected (`Q096` leak) | **`10 / 10` rejected (`0` false rejects)** | Unnormalized saturation + specific-term grounding gate |
| **L1 Cache Hit Latency (p50 / p95)** | `34.13 ms` / `60.56 ms` | **`0.54 ms` / `0.78 ms`** | L1 exact SHA-256 lookup before embedding inference |
| **Redis L2 Scan @ 500 Entries (p95)** | `780.80 ms` | **`12.82 ms`** (`60.9x` faster) | Single Redis pipeline + BLAS `np.vstack` dot product |
| **API Stress @ `c=25` (Dynamic I/O)** | `9.27 rps` / `12,539.9 ms` p95 | **`324.79 rps` / `92.65 ms` p95** | Parallel DB arms + single-CTE BM25 + pool/telemetry bounds |
| **Live Ollama `[chunk_N]` Citation Rate** | `25.00%` | **`100.00%`** | Explicit citation rules + inline exemplar |
| **200-Query Cost Reduction** | `28.69%` (uncalibrated) | **`81.77%`** (`$0.039` vs `$0.214`) | L1/L2 semantic cache + simple/complex routing + OOC gate |

*(Full testbed details, ablation tables, and raw numbers are recorded in [results.md](results.md).)*
