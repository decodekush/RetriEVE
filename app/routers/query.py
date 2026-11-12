from __future__ import annotations

import asyncio
import time
import uuid

from fastapi import APIRouter, Depends, Request

from app.db.postgres import PostgresStore
from app.dependencies import (
    get_embedder,
    get_graph,
    get_redis,
    get_store,
    verify_api_key,
)
from app.graph.rag_graph import RAGState
from app.models.schemas import (
    CacheInvalidateRequest,
    CacheInvalidateResponse,
    CacheResult,
    QueryRequest,
    QueryResponse,
)
from app.services.cache import SemanticCache
from app.services.cost_tracker import calculate_baseline_cost, write_cost
from app.services.embedder import Embedder
from app.services.generator import resolve_model_name
from app.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)

_TELEMETRY_SEM = asyncio.Semaphore(8)


async def _bounded_write_cost(request_id: str, cost_meta, store: PostgresStore) -> None:
    async with _TELEMETRY_SEM:
        await write_cost(request_id, cost_meta, store)


def _schedule_telemetry(
    request: Request,
    request_id: str,
    cost_meta,
    store: PostgresStore,
) -> None:
    pending: set[asyncio.Task[None]] | None = getattr(request.app.state, "bg_tasks", None)
    task = asyncio.create_task(_bounded_write_cost(request_id, cost_meta, store))
    if pending is not None:
        pending.add(task)
        task.add_done_callback(pending.discard)


def _cache_hit_response(
    *,
    request: Request,
    request_id: str,
    body: QueryRequest,
    cached: CacheResult,
    start: float,
    store: PostgresStore,
) -> QueryResponse:
    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    orig = cached.cost_metadata
    baseline_usd = orig.baseline_cost_usd or calculate_baseline_cost(
        orig.tokens_in,
        orig.tokens_out,
        complex_model=resolve_model_name("complex"),
    )
    hit_meta = orig.model_copy(
        update={
            "estimated_cost_usd": 0.0,
            "baseline_cost_usd": baseline_usd,
            "savings_usd": baseline_usd,
            "cache_hit": True,
            "latency_ms": latency_ms,
            "query_tier": "cached",
            "tenant_id": body.tenant_id,
            "corpus_version": body.corpus_version,
        }
    )
    _schedule_telemetry(request, request_id, hit_meta, store)
    logger.info(
        "query served from cache",
        extra={
            "request_id": request_id,
            "tenant_id": body.tenant_id,
            "corpus_version": body.corpus_version,
            "match_type": cached.match_type,
            "latency_ms": latency_ms,
        },
    )
    return QueryResponse(
        request_id=request_id,
        answer=cached.answer,
        cited_chunks=cached.cited_chunks,
        cost_metadata=hit_meta,
        latency_ms=latency_ms,
        tenant_id=body.tenant_id,
        corpus_version=body.corpus_version,
        complexity_tier="cached",
    )


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
async def query(
    body: QueryRequest,
    request: Request,
    store: PostgresStore = Depends(get_store),
    embedder: Embedder = Depends(get_embedder),
    redis=Depends(get_redis),
    compiled_graph=Depends(get_graph),
) -> QueryResponse:
    """Check L1 exact cache before embedding, check L2 semantic cache, run RAG graph."""
    start = time.perf_counter()
    request_id = str(uuid.uuid4())
    cache = SemanticCache(redis) if redis is not None else None

    # L1 exact-query hash lookup avoids neural embedding cost and latency completely
    if cache is not None and not body.bypass_cache:
        try:
            exact_hit = await cache.get_exact(
                body.query,
                tenant_id=body.tenant_id,
                corpus_version=body.corpus_version,
            )
            if exact_hit is not None:
                return _cache_hit_response(
                    request=request,
                    request_id=request_id,
                    body=body,
                    cached=exact_hit,
                    start=start,
                    store=store,
                )
        except Exception as exc:
            logger.warning("Redis unavailable on L1 check", extra={"error": str(exc)})

    embedding = (await embedder.embed([body.query]))[0]

    # L2 vectorized semantic similarity lookup
    if cache is not None and not body.bypass_cache:
        try:
            sem_hit = await cache.get_semantic(
                embedding,
                tenant_id=body.tenant_id,
                corpus_version=body.corpus_version,
            )
            if sem_hit is not None:
                return _cache_hit_response(
                    request=request,
                    request_id=request_id,
                    body=body,
                    cached=sem_hit,
                    start=start,
                    store=store,
                )
        except Exception as exc:
            logger.warning("Redis unavailable on L2 check", extra={"error": str(exc)})

    initial_state: RAGState = {
        "query": body.query,
        "query_embedding": embedding,
        "tenant_id": body.tenant_id,
        "corpus_version": body.corpus_version,
        "top_k": body.top_k,
        "retrieval_mode": body.retrieval_mode,
        "complexity": None,
        "retrieved_chunks": [],
        "answer": "",
        "cost_metadata": None,
        "cache_hit": False,
    }

    final_state: RAGState = await compiled_graph.ainvoke(initial_state)
    latency_ms = round((time.perf_counter() - start) * 1000, 3)

    raw_meta = final_state["cost_metadata"]
    if raw_meta is None:
        raise RuntimeError("RAG graph did not populate cost_metadata")

    cost_meta = raw_meta.model_copy(update={"latency_ms": latency_ms})
    tier = cost_meta.query_tier

    _schedule_telemetry(request, request_id, cost_meta, store)

    if cache is not None and not body.bypass_cache and tier != "rejected":
        try:
            await cache.set(
                embedding,
                final_state["answer"],
                cost_meta,
                tenant_id=body.tenant_id,
                corpus_version=body.corpus_version,
                query_text=body.query,
                cited_chunks=final_state["retrieved_chunks"],
            )
        except Exception as exc:
            logger.warning("Redis unavailable, skipping cache write", extra={"error": str(exc)})

    logger.info(
        "query complete",
        extra={
            "request_id": request_id,
            "tenant_id": body.tenant_id,
            "corpus_version": body.corpus_version,
            "tier": tier,
            "latency_ms": latency_ms,
            "cost_usd": cost_meta.estimated_cost_usd,
        },
    )

    return QueryResponse(
        request_id=request_id,
        answer=final_state["answer"],
        cited_chunks=final_state["retrieved_chunks"],
        cost_metadata=cost_meta,
        latency_ms=latency_ms,
        tenant_id=body.tenant_id,
        corpus_version=body.corpus_version,
        complexity_tier=tier,
    )


@router.post(
    "/cache/invalidate",
    response_model=CacheInvalidateResponse,
    dependencies=[Depends(verify_api_key)],
)
async def invalidate_cache(
    body: CacheInvalidateRequest,
    redis=Depends(get_redis),
) -> CacheInvalidateResponse:
    """Bump semantic cache epoch for a specific tenant and optional corpus version."""
    if redis is None:
        return CacheInvalidateResponse(
            tenant_id=body.tenant_id,
            corpus_version=body.corpus_version,
            invalidated_entries=0,
        )
    cache = SemanticCache(redis)
    count = await cache.invalidate(
        tenant_id=body.tenant_id,
        corpus_version=body.corpus_version,
    )
    return CacheInvalidateResponse(
        tenant_id=body.tenant_id,
        corpus_version=body.corpus_version,
        invalidated_entries=count,
    )
