# Acme Redis Semantic Cache Specification (v2.0)

## Eviction and TTL Policy

In v2.0, Redis stores tenant- and version-isolated semantic cache entries under `rag:cache:v2:{tenant}:{version}`.
The default cache TTL increased to `7200` seconds (2 hours).
Redis uses `maxmemory-policy allkeys-lfu` on port `6379` to retain frequently accessed queries under memory pressure.

## Similarity Thresholds and Two-Tier Lookup

Exact-query SHA-256 hash lookup executes first as an O(1) L1 cache check.
L2 semantic similarity matching enforces cosine threshold `0.94` using packed float32 vectors and pipelined evaluation.
On corpus ingestion, `POST /api/v1/cache/invalidate` or epoch increment clears stale version answers to prevent cross-version hallucinations.
