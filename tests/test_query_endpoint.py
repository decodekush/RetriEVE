from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.graph.rag_graph import build_graph
from app.main import app
from app.models.schemas import RetrievedChunk

_CHUNK = RetrievedChunk(
    doc_id="acme_v2_pgvector_runbook",
    chunk_index=0,
    score=0.89,
    text="The default asyncpg connection pool size in v2.0 increased to 50 connections.",
    source_file="pgvector_runbook.md",
    tenant_id="acme",
    corpus_version="v2.0",
    section_title="Connection Pool Defaults",
    dense_score=0.85,
    bm25_score=4.2,
    rrf_score=0.016,
    rerank_score=0.89,
)


def _wire_app_state(retriever_chunks: list[RetrievedChunk] | None = None):
    store_mock = AsyncMock()
    store_mock.ping = AsyncMock(return_value=True)
    store_mock.upsert_document = AsyncMock(return_value=1)
    store_mock.write_cost = AsyncMock(return_value=None)
    store_mock.fetch_metrics = AsyncMock(
        return_value={
            "total_queries": 10,
            "cache_hit_rate": 0.7,
            "avg_cost_usd": 0.00012,
            "total_cost_usd": 0.0012,
            "total_baseline_cost_usd": 0.0085,
            "avg_latency_ms": 42.5,
            "simple_query_count": 2,
            "complex_query_count": 1,
            "cached_query_count": 7,
            "rejected_query_count": 0,
        }
    )

    embedder_mock = AsyncMock()
    embedder_mock.embed = AsyncMock(return_value=[[0.1] * 768])

    pipe = MagicMock()
    pipe.hget = MagicMock()
    pipe.hset = MagicMock()
    pipe.expire = MagicMock()
    pipe.sadd = MagicMock()
    pipe.set = MagicMock()
    pipe.execute = AsyncMock(return_value=[])
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=pipe)
    cm.__aexit__ = AsyncMock(return_value=None)

    redis_mock = MagicMock()
    redis_mock.ping = AsyncMock(return_value=True)
    redis_mock.get = AsyncMock(return_value=None)
    redis_mock.smembers = AsyncMock(return_value=set())
    redis_mock.scard = AsyncMock(return_value=0)
    redis_mock.incr = AsyncMock(return_value=1)
    redis_mock.pipeline = MagicMock(return_value=cm)

    retriever_mock = AsyncMock()
    retriever_mock.retrieve = AsyncMock(
        return_value=[_CHUNK] if retriever_chunks is None else retriever_chunks
    )

    app.state.store = store_mock
    app.state.embedder = embedder_mock
    app.state.redis = redis_mock
    app.state.retriever = retriever_mock
    app.state.graph = build_graph(retriever_mock)
    app.state.bg_tasks = set()
    return store_mock, redis_mock, retriever_mock


@pytest.fixture()
def client():
    _wire_app_state()
    return TestClient(app, raise_server_exceptions=False)


def test_empty_query_returns_422(client):
    resp = client.post(
        "/api/v1/query",
        json={"query": ""},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 422


def test_missing_and_wrong_api_key_return_401(client):
    resp_missing = client.post("/api/v1/query", json={"query": "what is Redis?"})
    assert resp_missing.status_code == 401

    resp_wrong = client.post(
        "/api/v1/query",
        json={"query": "what is Redis?"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert resp_wrong.status_code == 401


def test_ingest_validation_and_sync_indexing(client):
    resp_bad = client.post(
        "/api/v1/ingest",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        headers={"X-API-Key": "test-key"},
    )
    assert resp_bad.status_code == 400

    resp_ok = client.post(
        "/api/v1/ingest",
        files={"file": ("doc.md", b"# Guide\n\nPool size is 50.", "text/markdown")},
        data={"tenant_id": "acme", "corpus_version": "v2.0", "sync": "true"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp_ok.status_code == 202
    body = resp_ok.json()
    assert body["status"] == "indexed"
    assert body["tenant_id"] == "acme"
    assert body["corpus_version"] == "v2.0"
    assert body["chunk_count"] == 1


def test_query_miss_and_redis_failure_resilience(client):
    with patch("app.services.generator.cfg") as gen_cfg:
        gen_cfg.LLM_PROVIDER = "mock"
        gen_cfg.GEMINI_API_KEY = ""
        gen_cfg.OLLAMA_SIMPLE_MODEL = "qwen2.5-coder:3b"
        gen_cfg.OLLAMA_COMPLEX_MODEL = "deepseek-r1"

        resp = client.post(
            "/api/v1/query",
            json={
                "query": "What is the connection pool max size?",
                "tenant_id": "acme",
                "corpus_version": "v2.0",
                "top_k": 3,
            },
            headers={"X-API-Key": "test-key"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["tenant_id"] == "acme"
    assert body["corpus_version"] == "v2.0"
    assert body["cost_metadata"]["cache_hit"] is False
    assert len(body["cited_chunks"]) == 1

    # Simulate Redis failure on cache lookup & write -> endpoint degrades gracefully
    app.state.redis.get = AsyncMock(side_effect=ConnectionError("redis down"))
    app.state.redis.pipeline = MagicMock(side_effect=ConnectionError("redis down"))
    resp_degraded = client.post(
        "/api/v1/query",
        json={"query": "What is the connection pool max size?", "tenant_id": "acme", "corpus_version": "v2.0"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp_degraded.status_code == 200

    # Verify L1 exact cache hit skips embedder.embed completely
    embedder_calls_before = app.state.embedder.embed.await_count
    app.state.redis.get = AsyncMock(side_effect=[b"0", b"entry1", b"0", b"entry1"])
    app.state.redis.hgetall = AsyncMock(
        return_value={
            b"answer": b"Pool size is 50 [chunk_0]",
            b"cited_chunks": b"[]",
            b"cost_metadata": (
                b'{"model_used":"mock-simple","tokens_in":100,"tokens_out":20,'
                b'"estimated_cost_usd":0.000027,"baseline_cost_usd":0.000325,'
                b'"savings_usd":0.000298,"cache_hit":false,"latency_ms":10.0}'
            ),
        }
    )
    resp_l1 = client.post(
        "/api/v1/query",
        json={"query": "What is the connection pool max size?", "tenant_id": "acme", "corpus_version": "v2.0"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp_l1.status_code == 200
    assert resp_l1.json()["cost_metadata"]["cache_hit"] is True
    assert app.state.embedder.embed.await_count == embedder_calls_before


def test_query_out_of_corpus_short_circuits_without_llm():
    _wire_app_state(retriever_chunks=[])
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/api/v1/query",
        json={"query": "What is the MongoDB Atlas shard key?", "tenant_id": "acme", "corpus_version": "v2.0"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["complexity_tier"] == "rejected"
    assert body["cost_metadata"]["model_used"] == "short-circuit"
    assert body["cost_metadata"]["estimated_cost_usd"] == 0.0


def test_health_and_metrics_endpoints(client):
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "postgres": "ok", "redis": "ok"}

    metrics_resp = client.get("/api/v1/metrics")
    assert metrics_resp.status_code == 200
    body = metrics_resp.json()
    for key in (
        "total_queries",
        "cache_hit_rate",
        "avg_cost_usd",
        "total_cost_usd",
        "total_baseline_cost_usd",
        "total_savings_usd",
        "cost_reduction_pct",
        "simple_query_count",
        "complex_query_count",
    ):
        assert key in body
