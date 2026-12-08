from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.embedder import Embedder, EmbeddingError


@pytest.mark.asyncio
async def test_hash_embedder_produces_normalized_768_dim_vectors():
    emb = Embedder(provider="hash", dims=768)
    assert emb.provider == "hash"
    assert await emb.embed([]) == []

    vecs = await emb.embed(["pgvector HNSW index", "pgvector HNSW index", "Redis semantic cache"])
    assert len(vecs) == 3
    assert len(vecs[0]) == 768
    assert vecs[0] == vecs[1]
    assert vecs[0] != vecs[2]


@pytest.mark.asyncio
async def test_embedder_retries_and_raises_after_exhaustion(monkeypatch):
    monkeypatch.setattr("app.services.embedder._BACKOFF", (0.0, 0.0, 0.0))
    emb = Embedder(provider="hash", dims=768)
    emb._provider = "fastembed"
    emb._call_provider = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]

    with pytest.raises(EmbeddingError, match="failed to embed batch"):
        await emb.embed(["hello"])
    assert emb._call_provider.call_count == 3


def test_app_lifespan_and_cache_invalidate_endpoint():
    fake_pool = AsyncMock()
    fake_pool.close = AsyncMock()
    fake_store = AsyncMock()
    fake_store.ping = AsyncMock(return_value=True)
    fake_redis = MagicMock()
    fake_redis.ping = AsyncMock(return_value=True)
    fake_redis.get = AsyncMock(return_value=None)
    fake_redis.scard = AsyncMock(return_value=1)
    fake_redis.incr = AsyncMock(return_value=1)
    fake_redis.aclose = AsyncMock()

    with (
        patch("app.main.create_pg_pool", AsyncMock(return_value=fake_pool)),
        patch("app.main.PostgresStore", return_value=fake_store),
        patch("app.main.aioredis.from_url", AsyncMock(return_value=fake_redis)),
        patch("app.main.Embedder", return_value=Embedder(provider="hash")),
        TestClient(app) as client,
    ):
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        inv = client.post(
            "/api/v1/cache/invalidate",
            json={"tenant_id": "acme", "corpus_version": "v1.0"},
            headers={"X-API-Key": "test-key"},
        )
        assert inv.status_code == 200
        assert inv.json()["invalidated_entries"] == 1
