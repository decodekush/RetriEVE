# RetriEVE — Hybrid Cost-Aware Semantic RAG Pipeline

**Production Retrieval-Augmented Generation (RAG) API** combining **PostgreSQL (`pgvector`)**, **dual-channel Okapi BM25**, **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder dynamic reranking**, **tenant- & version-isolated Redis semantic caching**, and **zero-LLM cost-aware model routing** — cutting simulated inference cost by **81.77%** while achieving **100% Hit@1**, **1.0000 MRR@5**, and **0 cross-version hallucinations**.

---

## Key Engineering Highlights

- **Cost-Aware Zero-LLM Routing (`100/100` accuracy, `54/54` edge cases)**: A calibrated heuristic router scores query complexity (analytical intent, version diffs, SQL/code traces, multi-hop clauses, length, prompt-injection resistance) with zero LLM overhead, routing simple lookups to fast small models (`gemini-2.5-flash` / `qwen2.5-coder:3b`) and multi-hop reasoning to flagship models (`gemini-2.5-pro` / `gemma-4-E4B-it`).
- **Hybrid Dense + Lexical Retrieval (`Hit@1 = 1.0000`, `Fact Recall@1 = 0.9222`)**: Executes `pgvector` HNSW cosine search and single-CTE dual-channel (`english` + `simple`) GIN Okapi BM25 concurrently via `asyncio.gather`, fusing rankings with Reciprocal Rank Fusion (`k=60`) and reranking via `Xenova/ms-marco-MiniLM-L-6-v2` + bounded feature saturation.
- **Zero Cross-Version Hallucinations (`0%` leakage)**: Redis semantic cache strictly isolates namespaces by `(tenant_id, corpus_version)` with **L1 pre-embed SHA-256 lookup (`0.54 ms` p50)**, **L2 pipelined BLAS matrix cosine (`7.68 ms` p50 @ 500 entries)**, and **O(1) atomic version-epoch invalidation** on corpus updates.
- **Calibrated Abstention Gate (`10/10` out-of-corpus rejected)**: Short-circuits unanswerable or cross-tenant queries before LLM generation (`$0.00` cost) using scale-preserving confidence + specific-term grounding checks.

---

## System Architecture

```mermaid
flowchart LR
    Client["Client Request\n(tenant_id, corpus_version, query)"] --> L1{"L1 Exact Cache\nRedis SHA-256\n(Pre-Embed)"}
    L1 -- "HIT (0.54 ms, $0)" --> Resp["QueryResponse\nAnswer + Citations + CostMetadata"]
    L1 -- "MISS" --> Emb["Embedder\n(BAAI/bge-base-en-v1.5\nor gemini-embedding-001)"]
    Emb --> L2{"L2 Semantic Cache\nRedis Pipeline + BLAS\nMatrix Cosine >= 0.92"}
    L2 -- "HIT (2-8 ms, $0)" --> Resp
    L2 -- "MISS" --> Router["Zero-LLM Complexity Router\n(Simple vs. Complex + Intent)"]

    Router -->|"Parallel Async Arms"| DB
    subgraph DB["PostgreSQL 18 + pgvector"]
        direction TB
        HNSW["Dense HNSW Cosine\n(m=16, ef_search=64)\nTenant + Version Filter"]
        BM25["Dual-Channel GIN FTS\n(english + simple)\nSingle-CTE Okapi BM25"]
    end

    HNSW --> RRF["Reciprocal Rank Fusion\n(RRF, k=60)"]
    BM25 --> RRF
    RRF --> Rerank["Dynamic Cross-Encoder\n& Feature Reranker"]
    Rerank --> Gate{"Grounding &\nAbstention Gate"}
    Gate -- "Insufficient Support" --> Reject["Short-Circuit Response\n($0 LLM Cost)"]
    Gate -- "Grounded: Simple" --> SimpleLLM["Small Tier LLM"]
    Gate -- "Grounded: Complex" --> ComplexLLM["Complex Tier LLM"]
    SimpleLLM --> Persist["Update L1/L2 Cache\n& Async query_costs"]
    ComplexLLM --> Persist
    Persist --> Resp
```

### Multi-Tenant & Cross-Version Cache Isolation

```mermaid
sequenceDiagram
    participant U as Caller
    participant API as FastAPI /query
    participant R as Redis (Epoch Namespaced)
    participant PG as Postgres (pgvector + BM25)

    U->>API: Query("pool size?", tenant="acme", version="v1.0")
    API->>R: Lookup rag:cache:v3:acme:v1.0:e0:*
    R-->>API: MISS -> Retrieve v1.0 chunks -> Answer: "10 [chunk_0]"
    API->>R: Store L1 + L2 under acme:v1.0:e0

    U->>API: Query("pool size?", tenant="acme", version="v2.0")
    API->>R: Lookup rag:cache:v3:acme:v2.0:e0:* (isolated!)
    R-->>API: MISS -> Retrieve v2.0 chunks -> Answer: "50 [chunk_0]"

    U->>API: POST /ingest (updated doc for acme v2.0)
    API->>PG: Upsert chunks + embeddings in transaction
    API->>R: INCR rag:cache:v3:epoch:acme:v2.0 (O(1) invalidation)
    Note over R: acme:v2.0 moves to e1; acme:v1.0:e0 stays warm!
```

---

## Verified Benchmark & Optimization Results

Measured on Apple Silicon (`aarch64`) against live **PostgreSQL 18 (`pgvector` 1.0.0)**, **Redis 8.12**, **FastEmbed ONNX (`BAAI/bge-base-en-v1.5` + `ms-marco-MiniLM-L-6-v2`)**, and **Ollama** across a 12-document multi-version engineering corpus and [eval_queries_100.json](eval/eval_queries_100.json) (100 labeled queries, 54 edge cases). Full details live in [results.md](results.md) and [Engineering.md](Engineering.md).

| Benchmark Dimension | Baseline v2 | Optimized v2.1 |
|---|---:|---:|
| **Router Accuracy (100 queries / 54 edge cases)** | `92.00%` / `87.04%` | **`100.00%` / `100.00%`** |
| **Hybrid Retrieval Hit@1 / MRR@5** | `0.9778` / `0.9889` | **`1.0000` / `1.0000`** |
| **Fact Recall@1 (Chunk Precision)** | `0.8556` | **`0.9222`** |
| **Out-of-Corpus Abstention (`10` queries)** | `0 / 10` rejected | **`10 / 10` rejected (`0` false rejects)** |
| **Cross-Version Hallucination Leakage** | `0` (cache) / `1` (retrieval) | **`0` end-to-end** |
| **L1 Cache Hit Latency (p50 / p95)** | `34.13 ms` / `60.56 ms` | **`0.54 ms` / `0.78 ms`** (`63x` faster) |
| **Redis L2 Scan @ 500 Entries (p95)** | `780.80 ms` | **`12.82 ms`** (`60.9x` faster) |
| **API Stress @ `c=25` (Dynamic I/O)** | `9.27 rps` / `12.54 s` p95 | **`324.79 rps` / `92.65 ms` p95** |
| **200-Query Workload Cost Reduction** | `28.69%` | **`81.77%`** (`$0.039` vs `$0.214`) |

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| **Vector + Lexical Store** | PostgreSQL 18 + `pgvector` | HNSW 768-dim cosine vectors + dual-channel GIN FTS + cost telemetry |
| **Retrieval & Fusion** | Okapi BM25 + RRF + MiniLM Cross-Encoder | Combines semantic recall with exact symbol/version matching |
| **Semantic Cache** | Redis 7/8 (`redis.asyncio`) | L1 SHA-256 fast path, L2 BLAS matrix scan, O(1) version epochs |
| **Orchestration** | LangGraph (`StateGraph`) | Compiled typed graph with pre-LLM abstention short-circuit |
| **API & Ingestion** | FastAPI + `asyncpg` + `pypdf` | Async connection pooling, structure-aware chunking (`.md`, `.txt`, `.pdf`) |
| **Providers** | Gemini (`google-genai`) / Ollama + FastEmbed | Zero-lock-in cloud or 100% local execution |

---

## Quickstart

### Option A: Docker Compose

```bash
git clone https://github.com/decodekush/RetriEVE.git
cd RetriEVE
cp .env.example .env
# Optional: set GEMINI_API_KEY and LLM_PROVIDER=gemini in .env (or use local Ollama + FastEmbed)
docker compose up --build
```

Verify health:
```bash
curl http://localhost:8000/health
# {"status":"ok","postgres":"ok","redis":"ok"}
```

### Option B: Local Development (macOS / Linux)

1. Ensure PostgreSQL (`pgvector` enabled) and Redis are running locally.
2. Create a virtual environment and install dependencies:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Configure `.env` (from `.env.example`) with your `POSTGRES_DSN`, `REDIS_URL`, and `API_KEY`, then start the API:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

---

## API Reference

### 1. Ingest a Document (`POST /api/v1/ingest`)
Supports `.md`, `.txt`, and `.pdf` with structure-aware heading & code-block chunking, atomic Postgres upsert, and automatic O(1) Redis epoch invalidation for `(tenant_id, corpus_version)`.

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "X-API-Key: retrieve-dev-key" \
  -F "file=@test_doc.md" \
  -F "tenant_id=acme" \
  -F "corpus_version=v2.0" \
  -F "sync=true"
```

### 2. Query Pipeline (`POST /api/v1/query`)

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "X-API-Key: retrieve-dev-key" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the default asyncpg connection pool size?",
    "tenant_id": "acme",
    "corpus_version": "v2.0",
    "top_k": 5,
    "retrieval_mode": "hybrid_rrf"
  }'
```

### 3. Invalidate Tenant/Version Cache (`POST /api/v1/cache/invalidate`)

```bash
curl -X POST http://localhost:8000/api/v1/cache/invalidate \
  -H "X-API-Key: retrieve-dev-key" \
  -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "corpus_version": "v2.0"}'
```

### 4. Cost & Routing Metrics (`GET /api/v1/metrics`)

```bash
curl "http://localhost:8000/api/v1/metrics?tenant_id=acme"
```

---

## Testing, Linting & Benchmarks

```bash
# Lint & static type checks
ruff check app/ tests/ eval/
mypy app/ eval/

# Full unit + live Postgres/Redis/Ollama integration suite (36 tests)
pytest tests/ -v --cov=app --cov-report=term-missing

# Run 100-query evaluation, retrieval ablation, and concurrency stress benchmarks
python -m eval.benchmark optimized
```

---

## Documentation Index
- **[Engineering.md](Engineering.md)** — First-principles bottleneck diagnosis, architectural diagrams, and RAG/systems optimizations.
- **[results.md](results.md)** — Full testing methodology, baseline vs. post-optimization numbers, ablation tables, and stress test telemetry.
