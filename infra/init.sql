CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    corpus_version TEXT NOT NULL DEFAULT 'v1.0',
    source_file TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    chunk_count INT NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, corpus_version, doc_id)
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_version_file
    ON documents (tenant_id, corpus_version, source_file);

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    corpus_version TEXT NOT NULL DEFAULT 'v1.0',
    chunk_index INT NOT NULL,
    source_file TEXT NOT NULL,
    section_title TEXT NOT NULL DEFAULT '',
    heading_path TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    token_count INT NOT NULL,
    embedding vector(768) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(section_title, '')), 'A') ||
        setweight(to_tsvector('english', text), 'B')
    ) STORED,
    tsv_simple tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(section_title, '') || ' ' || text)
    ) STORED,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, corpus_version, doc_id, chunk_index),
    FOREIGN KEY (tenant_id, corpus_version, doc_id)
        REFERENCES documents (tenant_id, corpus_version, doc_id)
        ON DELETE CASCADE
);

ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS tsv_simple tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(section_title, '') || ' ' || text)
    ) STORED;

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_version
    ON document_chunks (tenant_id, corpus_version);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON document_chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_simple_gin
    ON document_chunks USING gin (tsv_simple);

CREATE TABLE IF NOT EXISTS query_costs (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    corpus_version TEXT NOT NULL DEFAULT 'v1.0',
    query_tier TEXT NOT NULL,
    model_used TEXT NOT NULL,
    tokens_in INT NOT NULL DEFAULT 0,
    tokens_out INT NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    baseline_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    retrieval_mode TEXT NOT NULL DEFAULT 'hybrid_rrf',
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_costs_tenant_version_time
    ON query_costs (tenant_id, corpus_version, recorded_at DESC);
