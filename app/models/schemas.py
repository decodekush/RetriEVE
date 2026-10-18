from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single document chunk prepared for embedding and indexing."""

    text: str
    index: int
    token_count: int
    doc_id: str
    section_title: str = ""
    heading_path: str = ""
    tenant_id: str = "default"
    corpus_version: str = "v1.0"


class RetrievedChunk(BaseModel):
    """A retrieved chunk enriched with dense, BM25, RRF, and rerank scores."""

    doc_id: str
    chunk_index: int
    score: float
    text: str
    source_file: str
    tenant_id: str = "default"
    corpus_version: str = "v1.0"
    section_title: str = ""
    heading_path: str = ""
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class ComplexityResult(BaseModel):
    """Output of the zero-LLM query complexity classifier."""

    score: float
    tier: Literal["simple", "complex"]
    signals: list[str]
    intent: str = "factual"


class CostMetadata(BaseModel):
    """Per-request inference cost, savings, cache, and latency telemetry."""

    model_used: str
    tokens_in: int
    tokens_out: int
    estimated_cost_usd: float
    baseline_cost_usd: float = 0.0
    savings_usd: float = 0.0
    cache_hit: bool
    latency_ms: float
    query_tier: str = "simple"
    tenant_id: str = "default"
    corpus_version: str = "v1.0"
    retrieval_mode: str = "hybrid_rrf"


class CacheResult(BaseModel):
    """Cached query answer and metadata scoped to tenant and corpus version."""

    answer: str
    cited_chunks: list[RetrievedChunk] = Field(default_factory=list)
    cost_metadata: CostMetadata
    cache_hit: bool = True
    similarity: float = 1.0
    match_type: Literal["exact", "semantic"] = "semantic"


class GeneratorResponse(BaseModel):
    """Response from the LLM generation provider."""

    answer: str
    cited_chunk_ids: list[str]
    tokens_in: int
    tokens_out: int


class IngestResponse(BaseModel):
    """Response returned after document ingestion is accepted or completed."""

    request_id: str
    doc_id: str
    tenant_id: str
    corpus_version: str
    chunk_count: int = 0
    status: str


class QueryRequest(BaseModel):
    """Incoming RAG query payload scoped to a tenant and corpus version."""

    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    corpus_version: str = Field(default="v1.0", min_length=1, max_length=64)
    retrieval_mode: Literal["hybrid_rrf", "dense", "bm25"] = "hybrid_rrf"
    bypass_cache: bool = False


class QueryResponse(BaseModel):
    """Full API response for a RAG query."""

    request_id: str
    answer: str
    cited_chunks: list[RetrievedChunk]
    cost_metadata: CostMetadata
    latency_ms: float
    tenant_id: str
    corpus_version: str
    complexity_tier: str = "simple"


class CacheInvalidateRequest(BaseModel):
    """Payload to invalidate cached entries for a tenant/version namespace."""

    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    corpus_version: str | None = Field(default=None, max_length=64)


class CacheInvalidateResponse(BaseModel):
    """Confirmation of semantic cache invalidation."""

    tenant_id: str
    corpus_version: str | None
    invalidated_entries: int


class HealthResponse(BaseModel):
    """Live dependency health status."""

    status: str
    postgres: str
    redis: str


class MetricsResponse(BaseModel):
    """Aggregated system cost, cache, latency, and routing metrics."""

    total_queries: int
    cache_hit_rate: float
    avg_cost_usd: float
    total_cost_usd: float
    total_baseline_cost_usd: float = 0.0
    total_savings_usd: float = 0.0
    cost_reduction_pct: float = 0.0
    avg_latency_ms: float = 0.0
    simple_query_count: int
    complex_query_count: int
    cached_query_count: int = 0
    rejected_query_count: int = 0
