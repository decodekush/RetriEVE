import json
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.models.schemas import CostMetadata, RetrievedChunk
from app.services.cache import SemanticCache, _cosine


def _make_cost_meta(**kwargs) -> CostMetadata:
    defaults = {
        "model_used": "gemini-2.5-flash",
        "tokens_in": 100,
        "tokens_out": 50,
        "estimated_cost_usd": 0.000045,
        "baseline_cost_usd": 0.000625,
        "savings_usd": 0.00058,
        "cache_hit": False,
        "latency_ms": 120.0,
        "query_tier": "simple",
        "tenant_id": "acme",
        "corpus_version": "v1.0",
    }
    defaults.update(kwargs)
    return CostMetadata(**defaults)


def _unit_vec(size: int = 768, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.random(size).astype(np.float32)
    return (vec / np.linalg.norm(vec)).tolist()


def _mock_pipeline(execute_return=None):
    pipe = MagicMock()
    pipe.hget = MagicMock()
    pipe.hset = MagicMock()
    pipe.expire = MagicMock()
    pipe.sadd = MagicMock()
    pipe.set = MagicMock()
    pipe.execute = AsyncMock(return_value=execute_return if execute_return is not None else [])

    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=pipe)
    cm.__aexit__ = AsyncMock(return_value=None)
    return cm, pipe


def test_cosine_identities():
    vec = _unit_vec()
    assert abs(_cosine(vec, vec) - 1.0) < 1e-5
    assert abs(_cosine([1.0, 0.0], [0.0, 1.0])) < 1e-6
    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


@pytest.mark.asyncio
async def test_cache_get_returns_none_when_empty():
    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.smembers = AsyncMock(return_value=set())
    cache = SemanticCache(redis)
    assert await cache.get(_unit_vec(), tenant_id="acme", corpus_version="v1.0") is None


@pytest.mark.asyncio
async def test_cache_get_hit_preserves_citations_and_scopes_epoch_namespace():
    vec = _unit_vec(seed=1)
    emb_bytes = np.asarray(vec, dtype=np.float32).tobytes()
    cost_meta = _make_cost_meta()
    chunk = RetrievedChunk(
        doc_id="acme_v1_pgvector",
        chunk_index=0,
        score=0.88,
        text="Pool size is 10",
        source_file="pgvector.md",
        tenant_id="acme",
        corpus_version="v1.0",
    )

    cm, _ = _mock_pipeline(execute_return=[emb_bytes])
    redis = MagicMock()
    redis.get = AsyncMock(return_value=b"3")
    redis.smembers = AsyncMock(return_value={b"entry1"})
    redis.pipeline = MagicMock(return_value=cm)
    redis.hgetall = AsyncMock(
        return_value={
            b"answer": b"Pool size is 10 [chunk_0]",
            b"cited_chunks": json.dumps([chunk.model_dump()]).encode(),
            b"cost_metadata": cost_meta.model_dump_json().encode(),
        }
    )

    cache = SemanticCache(redis)
    hit = await cache.get(vec, tenant_id="acme", corpus_version="v1.0")
    assert hit is not None
    assert hit.answer == "Pool size is 10 [chunk_0]"
    assert len(hit.cited_chunks) == 1
    assert hit.cited_chunks[0].doc_id == "acme_v1_pgvector"
    redis.smembers.assert_called_once_with("rag:cache:v3:acme:v1.0:e3:idx")


@pytest.mark.asyncio
async def test_cache_get_miss_below_threshold():
    vec_a = _unit_vec(seed=1)
    vec_b = _unit_vec(seed=99)

    cm, _ = _mock_pipeline(execute_return=[np.asarray(vec_a, dtype=np.float32).tobytes()])
    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.smembers = AsyncMock(return_value={b"entry1"})
    redis.pipeline = MagicMock(return_value=cm)

    with patch("app.services.cache.cfg") as mock_cfg:
        mock_cfg.CACHE_EXACT_MATCH_ENABLED = False
        mock_cfg.CACHE_SIMILARITY_THRESHOLD = 0.92
        mock_cfg.CACHE_MAX_SCAN_ENTRIES = 500
        cache = SemanticCache(redis)
        miss = await cache.get(vec_b, tenant_id="acme", corpus_version="v1.0")
    assert miss is None


@pytest.mark.asyncio
async def test_cache_set_pipelines_packed_float32_and_exact_hash():
    cm, pipe = _mock_pipeline()
    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.pipeline = MagicMock(return_value=cm)

    cache = SemanticCache(redis)
    vec = _unit_vec()
    cost_meta = _make_cost_meta()
    await cache.set(
        vec,
        "Pool size is 50",
        cost_meta,
        tenant_id="acme",
        corpus_version="v2.0",
        query_text="What is pool size?",
    )

    pipe.hset.assert_called_once()
    mapping = pipe.hset.call_args.kwargs["mapping"]
    assert mapping["tenant_id"] == "acme"
    assert mapping["corpus_version"] == "v2.0"
    assert isinstance(mapping["embedding"], bytes)
    assert len(mapping["embedding"]) == 768 * 4
    assert pipe.sadd.call_args_list[0].args[0] == "rag:cache:v3:acme:v2.0:e0:idx"
    pipe.set.assert_called_once()
    pipe.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_cache_invalidate_uses_o1_epoch_increment():
    redis = MagicMock()
    redis.get = AsyncMock(return_value=b"2")
    redis.scard = AsyncMock(return_value=7)
    redis.incr = AsyncMock(return_value=3)

    cache = SemanticCache(redis)
    invalidated = await cache.invalidate(tenant_id="acme", corpus_version="v1.0")
    assert invalidated == 7
    redis.scard.assert_awaited_once_with("rag:cache:v3:acme:v1.0:e2:idx")
    redis.incr.assert_awaited_once_with("rag:cache:v3:epoch:acme:v1.0")
