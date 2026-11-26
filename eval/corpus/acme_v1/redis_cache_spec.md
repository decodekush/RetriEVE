# Acme Redis Semantic Cache Specification (v1.0)

## Eviction and TTL Policy

In v1.0, Redis 7 stores semantic cache hashes under prefix `rag:cache:v1`.
The default cache TTL is `1800` seconds (30 minutes).
Redis runs with `maxmemory-policy volatile-lru` on port `6379` and limits linear scan batches to `500` entries.

## Similarity Thresholds

Semantic cache hit matching uses cosine similarity with threshold `0.90`.
Queries scoring below `0.90` fall through to the hybrid retrieval pipeline.
Exact-query SHA-256 fast-path hashing is disabled in v1.0.
