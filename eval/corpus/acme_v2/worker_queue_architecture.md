# Acme Worker Queue Architecture (v2.0)

## Ingestion Pipeline

In v2.0, Kafka ingestion scaled to `12` partitions under consumer group `acme-rag-v2`.
Workers embed `128` chunks per batch and compute deterministic SHA-256 content hashes for idempotent upserts.
Failed payloads after 3 exponential-backoff retries move to dead-letter topic `rag-dlq-v2`.
