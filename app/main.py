from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI, Query

from app.config import cfg
from app.db.postgres import PostgresStore, create_pg_pool
from app.graph.rag_graph import build_graph
from app.models.schemas import HealthResponse, MetricsResponse
from app.routers import ingest, query
from app.services.embedder import Embedder
from app.services.reranker import DynamicReranker
from app.services.retriever import HybridRetriever
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize PostgreSQL pgvector pool, Redis, Embedder, Reranker, and RAG graph."""
    pool = await create_pg_pool(cfg.POSTGRES_DSN)
    store = PostgresStore(pool)
    app.state.pg_pool = pool
    app.state.store = store
    logger.info("postgres pgvector connected")

    redis_client = await aioredis.from_url(cfg.REDIS_URL, decode_responses=False)
    await redis_client.ping()
    app.state.redis = redis_client
    logger.info("redis connected", extra={"url": cfg.REDIS_URL})

    app.state.embedder = Embedder()
    reranker = DynamicReranker()
    retriever = HybridRetriever(pool=pool, reranker=reranker)
    app.state.retriever = retriever
    app.state.graph = build_graph(retriever)
    app.state.bg_tasks = set()
    logger.info("hybrid rag pipeline compiled and ready")

    yield

    pending = list(app.state.bg_tasks)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    await pool.close()
    await redis_client.aclose()
    logger.info("connections closed")


app = FastAPI(
    title="RetriEVE — Hybrid Cost-Aware RAG",
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(ingest.router, prefix="/api/v1")
app.include_router(query.router, prefix="/api/v1")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Live connectivity check for PostgreSQL (pgvector) and Redis."""
    pg_status = "ok"
    redis_status = "ok"

    try:
        ok = await app.state.store.ping()
        if not ok:
            pg_status = "error: ping returned false"
    except Exception as exc:
        pg_status = f"error: {exc}"

    try:
        await app.state.redis.ping()
    except Exception as exc:
        redis_status = f"error: {exc}"

    overall = "ok" if pg_status == "ok" and redis_status == "ok" else "degraded"
    return HealthResponse(status=overall, postgres=pg_status, redis=redis_status)


@app.get("/api/v1/metrics", response_model=MetricsResponse)
async def metrics(
    tenant_id: str | None = Query(default=None),
    corpus_version: str | None = Query(default=None),
) -> MetricsResponse:
    """Aggregate query costs, cache hit rates, latency, and routing stats from PostgreSQL."""
    row = await app.state.store.fetch_metrics(
        tenant_id=tenant_id,
        corpus_version=corpus_version,
    )
    total_cost = float(row.get("total_cost_usd", 0.0) or 0.0)
    baseline_cost = float(row.get("total_baseline_cost_usd", 0.0) or 0.0)
    savings = max(0.0, baseline_cost - total_cost)
    reduction_pct = (savings / baseline_cost * 100.0) if baseline_cost > 0.0 else 0.0

    return MetricsResponse(
        total_queries=int(row.get("total_queries", 0) or 0),
        cache_hit_rate=round(float(row.get("cache_hit_rate", 0.0) or 0.0), 4),
        avg_cost_usd=round(float(row.get("avg_cost_usd", 0.0) or 0.0), 8),
        total_cost_usd=round(total_cost, 8),
        total_baseline_cost_usd=round(baseline_cost, 8),
        total_savings_usd=round(savings, 8),
        cost_reduction_pct=round(reduction_pct, 2),
        avg_latency_ms=round(float(row.get("avg_latency_ms", 0.0) or 0.0), 2),
        simple_query_count=int(row.get("simple_query_count", 0) or 0),
        complex_query_count=int(row.get("complex_query_count", 0) or 0),
        cached_query_count=int(row.get("cached_query_count", 0) or 0),
        rejected_query_count=int(row.get("rejected_query_count", 0) or 0),
    )
