import pytest

from app.models.schemas import RetrievedChunk
from app.services.reranker import DynamicReranker, has_grounded_support, specific_grounding_ratio
from app.services.retriever import _build_or_tsquery, _query_terms, compute_okapi_bm25, fuse_rrf


def test_query_terms_and_tsquery_splitting_for_technical_symbols():
    terms = _query_terms("What triggers ERR_POOL_EXHAUSTED in hnsw.ef_search v2.0?")
    assert "err_pool_exhausted" in terms
    assert "hnsw.ef_search" in terms
    tsq = _build_or_tsquery(terms)
    assert "err" in tsq and "pool" in tsq and "exhausted" in tsq
    assert "hnsw" in tsq and "search" in tsq


def test_compute_okapi_bm25_ranks_exact_identifier_and_title_highest():
    candidates = [
        {
            "doc_id": "d1",
            "chunk_index": 0,
            "source_file": "a.md",
            "section_title": "Redis TTL",
            "text": "Redis cache TTL is 7200 seconds with allkeys-lfu eviction.",
            "token_count": 12,
        },
        {
            "doc_id": "d2",
            "chunk_index": 0,
            "source_file": "b.md",
            "section_title": "ERR_POOL_EXHAUSTED Recovery",
            "text": "Error ERR_POOL_EXHAUSTED occurs when pool exceeds 50 connections.",
            "token_count": 11,
        },
    ]
    terms = _query_terms("ERR_POOL_EXHAUSTED recovery")
    ranked = compute_okapi_bm25(query_terms=terms, candidates=candidates, corpus_size=20, avgdl=12.0)
    assert len(ranked) == 1
    assert ranked[0][0]["doc_id"] == "d2"
    assert ranked[0][1] > 0.0


def test_fuse_rrf_combines_dense_and_bm25_ranks():
    dense_rows = [
        {"doc_id": "d1", "chunk_index": 0, "text": "a", "source_file": "a.md", "dense_score": 0.9},
        {"doc_id": "d2", "chunk_index": 0, "text": "b", "source_file": "b.md", "dense_score": 0.8},
    ]
    bm25_rows = [
        ({"doc_id": "d2", "chunk_index": 0, "text": "b", "source_file": "b.md"}, 5.5),
        ({"doc_id": "d3", "chunk_index": 0, "text": "c", "source_file": "c.md"}, 3.2),
    ]
    fused = fuse_rrf(dense_rows=dense_rows, bm25_rows=bm25_rows, rrf_k=60, w_dense=0.55, w_bm25=0.45)
    # d2 appears in both arms (#2 dense + #1 bm25) and beats single-arm docs
    assert fused[0].doc_id == "d2"
    assert fused[0].dense_score == 0.8
    assert fused[0].bm25_score == 5.5


@pytest.mark.asyncio
async def test_dynamic_reranker_prefers_exact_version_and_symbol_match():
    chunks = [
        RetrievedChunk(
            doc_id="v1",
            chunk_index=0,
            score=0.016,
            text="In v1.0 error ERR_PGV_001 means missing extension.",
            source_file="v1.md",
            section_title="Errors",
            dense_score=0.72,
            bm25_score=2.1,
            rrf_score=0.016,
        ),
        RetrievedChunk(
            doc_id="v2",
            chunk_index=0,
            score=0.016,
            text="In v2.0 error ERR_POOL_EXHAUSTED requires PgBouncer.",
            source_file="v2.md",
            section_title="Errors",
            dense_score=0.70,
            bm25_score=4.5,
            rrf_score=0.016,
        ),
    ]
    reranker = DynamicReranker(mode="dynamic")
    out = await reranker.rerank(
        "How to resolve ERR_POOL_EXHAUSTED in v2.0?",
        chunks,
        top_k=2,
        intent="version_specific",
    )
    assert out[0].doc_id == "v2"
    assert out[0].rerank_score > out[1].rerank_score


def test_grounding_gate_rejects_out_of_corpus_queries():
    irrelevant_chunk = RetrievedChunk(
        doc_id="acme_v2_gateway",
        chunk_index=0,
        score=0.45,
        text="Acme v2.0 API gateway rate limit is 600 requests per minute with Retry-After.",
        source_file="gateway.md",
        tenant_id="acme",
        corpus_version="v2.0",
        section_title="Rate Limits",
        dense_score=0.62,
        bm25_score=0.12,
    )
    assert (
        specific_grounding_ratio(
            "What is the RabbitMQ prefetch count in Acme v2.0?",
            irrelevant_chunk,
            tenant_id="acme",
            corpus_version="v2.0",
        )
        == 0.0
    )
    assert not has_grounded_support(
        "What is the RabbitMQ prefetch count in Acme v2.0?",
        [irrelevant_chunk],
        tenant_id="acme",
        corpus_version="v2.0",
    )
    assert has_grounded_support(
        "What is the API gateway rate limit in Acme v2.0?",
        [irrelevant_chunk],
        tenant_id="acme",
        corpus_version="v2.0",
    )
