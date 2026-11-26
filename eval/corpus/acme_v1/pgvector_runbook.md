# Acme PostgreSQL & pgvector Runbook (v1.0)

## Vector Index Configuration

In corpus release v1.0, Acme uses PostgreSQL 16 with `pgvector` 0.7.0.
The HNSW cosine index on `document_chunks.embedding` is configured with `m = 16` and `ef_construction = 64`.
At query time, `SET LOCAL hnsw.ef_search = 40` balances p95 search latency under 12ms.

## Connection Pool Defaults

The default asyncpg connection pool size for v1.0 is `10` connections per worker (`POSTGRES_POOL_MIN=2`, `POSTGRES_POOL_MAX=10`).
Statement query timeout is fixed at `5000ms` via `statement_timeout = 5000`.

## Error Codes and Recovery

Error `ERR_PGV_001` indicates the `vector` extension has not been initialized in the target database.
Run `CREATE EXTENSION IF NOT EXISTS vector;` before running migrations.
Error `ERR_PGV_002` indicates dimension mismatch where vectors are not 768 dimensions.

```sql
CREATE INDEX idx_chunks_embedding_hnsw
ON document_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```
