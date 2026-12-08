from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app.config import cfg
from app.db.postgres import PostgresStore, create_pg_pool
from app.graph.rag_graph import build_graph
from app.main import app
from app.services.embedder import Embedder
from app.services.reranker import DynamicReranker
from app.services.retriever import HybridRetriever


@pytest_asyncio.fixture(scope="module")
async def live_pipeline():
    """Wire FastAPI app state to live PostgreSQL pgvector, Redis DB 15, and FastEmbed."""
    dsn = cfg.POSTGRES_DSN
    pool = await create_pg_pool(dsn)
    store = PostgresStore(pool)
    redis_client = await aioredis.from_url(cfg.REDIS_URL, decode_responses=False)
    await redis_client.flushdb()

    # Clean test database tables before running integration assertions
    async with pool.acquire() as conn:
        await conn.execute("TRUNCATE TABLE query_costs, document_chunks, documents RESTART IDENTITY CASCADE")

    embedder = Embedder(provider="fastembed")
    reranker = DynamicReranker(mode="cross_encoder")
    retriever = HybridRetriever(pool=pool, reranker=reranker)
    graph = build_graph(retriever)

    app.state.pg_pool = pool
    app.state.store = store
    app.state.redis = redis_client
    app.state.embedder = embedder
    app.state.retriever = retriever
    app.state.graph = graph
    app.state.bg_tasks = set()

    yield store, redis_client

    await redis_client.flushdb()
    await redis_client.aclose()
    await pool.close()


@pytest.mark.asyncio
async def test_e2e_cross_version_and_tenant_isolation(live_pipeline):
    """Verify real Postgres pgvector + Redis isolates v1.0 vs v2.0 and acme vs globex."""
    headers = {"X-API-Key": cfg.API_KEY}
    corpus_root = Path(__file__).resolve().parent.parent / "eval" / "corpus"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "postgres": "ok", "redis": "ok"}

        # Ingest v1.0, v2.0 (acme), and v1.0 (globex)
        uploads = [
            ("acme", "v1.0", "acme_v1_pgvector_runbook", corpus_root / "acme_v1" / "pgvector_runbook.md"),
            ("acme", "v2.0", "acme_v2_pgvector_runbook", corpus_root / "acme_v2" / "pgvector_runbook.md"),
            ("globex", "v1.0", "globex_v1_vector_policy", corpus_root / "globex_v1" / "globex_vector_policy.md"),
        ]
        for tenant_id, version, doc_id, path in uploads:
            resp = await client.post(
                "/api/v1/ingest",
                files={"file": (path.name, path.read_bytes(), "text/markdown")},
                data={
                    "tenant_id": tenant_id,
                    "corpus_version": version,
                    "doc_id": doc_id,
                    "sync": "true",
                },
                headers=headers,
            )
            assert resp.status_code == 202
            assert resp.json()["chunk_count"] >= 2

        # 1) Query v1.0 -> populates Redis cache under (acme, v1.0)
        q_pool = "What is the default asyncpg connection pool size?"
        r_v1 = await client.post(
            "/api/v1/query",
            json={"query": q_pool, "tenant_id": "acme", "corpus_version": "v1.0", "top_k": 3},
            headers=headers,
        )
        assert r_v1.status_code == 200
        b_v1 = r_v1.json()
        assert b_v1["cost_metadata"]["cache_hit"] is False
        assert "10" in b_v1["cited_chunks"][0]["text"]
        assert "POSTGRES_POOL_MAX=50" not in b_v1["cited_chunks"][0]["text"]
        assert "50 connections" not in b_v1["cited_chunks"][0]["text"]

        # 2) Repeat exact query on v2.0 -> MUST NOT hit v1.0 cache! Must return 50!
        r_v2 = await client.post(
            "/api/v1/query",
            json={"query": q_pool, "tenant_id": "acme", "corpus_version": "v2.0", "top_k": 3},
            headers=headers,
        )
        assert r_v2.status_code == 200
        b_v2 = r_v2.json()
        assert b_v2["cost_metadata"]["cache_hit"] is False
        assert "50" in b_v2["cited_chunks"][0]["text"]
        assert "POSTGRES_POOL_MAX=10" not in b_v2["cited_chunks"][0]["text"]

        # 3) Repeat query on globex v1.0 -> MUST return 25, zero acme leakage!
        r_glx = await client.post(
            "/api/v1/query",
            json={"query": q_pool, "tenant_id": "globex", "corpus_version": "v1.0", "top_k": 3},
            headers=headers,
        )
        assert r_glx.status_code == 200
        b_glx = r_glx.json()
        assert b_glx["cost_metadata"]["cache_hit"] is False
        assert "25" in b_glx["cited_chunks"][0]["text"]

        # 4) Paraphrased semantic query on acme v2.0 -> SHOULD hit semantic cache!
        r_v2_para = await client.post(
            "/api/v1/query",
            json={
                "query": "What is the asyncpg default connection pool size?",
                "tenant_id": "acme",
                "corpus_version": "v2.0",
                "top_k": 3,
            },
            headers=headers,
        )
        assert r_v2_para.status_code == 200
        b_para = r_v2_para.json()
        assert b_para["cost_metadata"]["cache_hit"] is True
        assert b_para["cost_metadata"]["estimated_cost_usd"] == 0.0
        assert len(b_para["cited_chunks"]) >= 1

        # 5) Re-ingest updated v2.0 doc -> invalidates acme v2.0 cache automatically
        resp_upd = await client.post(
            "/api/v1/ingest",
            files={
                "file": (
                    "pgvector_runbook.md",
                    b"# Acme Runbook (v2.0)\n\n## Connection Pool Defaults\n\nPool size updated to 64.",
                    "text/markdown",
                )
            },
            data={
                "tenant_id": "acme",
                "corpus_version": "v2.0",
                "doc_id": "acme_v2_pgvector_runbook",
                "sync": "true",
            },
            headers=headers,
        )
        assert resp_upd.status_code == 202

        r_v2_after = await client.post(
            "/api/v1/query",
            json={"query": q_pool, "tenant_id": "acme", "corpus_version": "v2.0", "top_k": 3},
            headers=headers,
        )
        b_after = r_v2_after.json()
        assert b_after["cost_metadata"]["cache_hit"] is False
        assert "64" in b_after["cited_chunks"][0]["text"]

        # Meanwhile acme v1.0 cache MUST still be warm and untouched!
        r_v1_warm = await client.post(
            "/api/v1/query",
            json={"query": q_pool, "tenant_id": "acme", "corpus_version": "v1.0", "top_k": 3},
            headers=headers,
        )
        assert r_v1_warm.json()["cost_metadata"]["cache_hit"] is True

        # Drain background cost tasks and inspect /api/v1/metrics
        import asyncio
        if app.state.bg_tasks:
            await asyncio.gather(*list(app.state.bg_tasks))

        m_resp = await client.get("/api/v1/metrics", params={"tenant_id": "acme"})
        assert m_resp.status_code == 200
        m_body = m_resp.json()
        assert m_body["total_queries"] >= 4
        assert m_body["cache_hit_rate"] > 0.0
        assert m_body["total_savings_usd"] > 0.0


@pytest.mark.asyncio
async def test_e2e_live_ollama_grounded_generation(live_pipeline, monkeypatch):
    """Run live end-to-end query using local Ollama simple tier model."""
    # Check Ollama availability first
    try:
        async with httpx.AsyncClient(timeout=3.0) as probe:
            ok = (await probe.get(f"{cfg.OLLAMA_BASE_URL}/api/tags")).status_code == 200
    except Exception:
        ok = False
    if not ok:
        pytest.skip("Ollama service not reachable locally")

    monkeypatch.setattr("app.services.generator.cfg.LLM_PROVIDER", "ollama")
    headers = {"X-API-Key": cfg.API_KEY}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/query",
            json={
                "query": "What is the error code ERR_PGV_001 in Acme v1.0?",
                "tenant_id": "acme",
                "corpus_version": "v1.0",
                "bypass_cache": True,
                "top_k": 3,
            },
            headers=headers,
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["cost_metadata"]["model_used"] == cfg.OLLAMA_SIMPLE_MODEL
    assert body["cost_metadata"]["tokens_in"] > 0
    assert body["cost_metadata"]["tokens_out"] > 0
    assert "ERR_PGV_001" in body["answer"] or "vector" in body["answer"].lower()
