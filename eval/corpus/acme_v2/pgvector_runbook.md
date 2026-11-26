# Acme PostgreSQL & pgvector Runbook (v2.0)

## Vector Index Configuration

In corpus release v2.0, Acme upgraded to PostgreSQL 18 with `pgvector` 1.0.0.
The HNSW cosine index uses `m = 32` and `ef_construction = 128` to improve recall@10 on dense technical code chunks.
At query time, `SET LOCAL hnsw.ef_search = 96` is enforced inside read transactions.

## Connection Pool Defaults

The default asyncpg connection pool size in v2.0 increased to `50` connections per worker (`POSTGRES_POOL_MIN=5`, `POSTGRES_POOL_MAX=50`).
Statement query timeout was tightened to `2500ms` via `statement_timeout = 2500`.

## Error Codes and Recovery

Error `ERR_POOL_EXHAUSTED` replaces legacy timeout behavior when concurrent queries exceed 50 active pool connections; enable PgBouncer transaction pooling or reduce `RETRIEVAL_DENSE_K`.
Error `ERR_PGV_002` indicates dimension mismatch where vectors are not 768 dimensions.

```sql
DROP INDEX IF EXISTS idx_chunks_embedding_hnsw;
CREATE INDEX idx_chunks_embedding_hnsw
ON document_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 32, ef_construction = 128);
```
