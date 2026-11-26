# Globex Vector Indexing & Residency Policy (v1.0)

## Index Strategy and Pool Size

Globex mandates `IVFFlat` indexing on pgvector (`lists = 100`, `probes = 10`) rather than HNSW to minimize memory footprint on multi-tenant shards.
The PostgreSQL connection pool size for Globex is `25` connections per pod.

## Data Residency and Error Codes

All Globex vectors and cache keys must remain pinned to region `eu-central-1`.
Error `GLX_VEC_409` indicates a cross-tenant or cross-region vector access violation blocked at the database predicate layer.
