# Acme Worker Queue Architecture (v1.0)

## Ingestion Pipeline

Document ingestion events are published to Kafka with `6` partitions.
Workers run under consumer group `acme-rag-v1` with an embedding batch size of `64` chunks per API request.
Failed ingestion payloads after 3 retries route to dead-letter topic `rag-dlq-v1`.
