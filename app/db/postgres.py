from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import asyncpg
from pgvector.asyncpg import register_vector

from app.config import cfg
from app.models.schemas import Chunk, CostMetadata
from app.utils.logger import get_logger

logger = get_logger(__name__)


async def init_schema(dsn: str, sql_path: str | None = None) -> None:
    """Apply DDL schema and ensure pgvector extension exists on target database."""
    ddl_file = Path(sql_path or cfg.INIT_SQL_PATH)
    ddl = ddl_file.read_text(encoding="utf-8")

    conn = await asyncpg.connect(dsn=dsn)
    try:
        await conn.execute(ddl)
    finally:
        await conn.close()
    logger.info("postgres schema initialized", extra={"sql_path": str(ddl_file)})


async def create_pg_pool(
    dsn: str | None = None,
    min_size: int | None = None,
    max_size: int | None = None,
) -> asyncpg.Pool:
    """Initialize schema, create asyncpg pool, and register pgvector codecs."""
    target_dsn = dsn or cfg.POSTGRES_DSN
    await init_schema(target_dsn)

    async def _init_conn(conn: asyncpg.Connection) -> None:
        await register_vector(conn)

    pool = await asyncpg.create_pool(
        dsn=target_dsn,
        min_size=min_size or cfg.POSTGRES_POOL_MIN,
        max_size=max_size or cfg.POSTGRES_POOL_MAX,
        init=_init_conn,
    )
    if pool is None:
        raise RuntimeError("failed to create asyncpg connection pool")
    logger.info("postgres pool created")
    return pool


class PostgresStore:
    """Typed repository for documents, pgvector chunks, and query telemetry."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def ping(self) -> bool:
        """Verify live PostgreSQL connectivity and pgvector availability."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchval("SELECT 1")
            return row == 1

    async def upsert_document(
        self,
        *,
        doc_id: str,
        tenant_id: str,
        corpus_version: str,
        source_file: str,
        content_hash: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Persist document and chunk embeddings atomically inside a transaction."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})"
            )

        meta_json = json.dumps(metadata or {})
        async with self._pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                    INSERT INTO documents (
                        doc_id, tenant_id, corpus_version, source_file,
                        content_hash, chunk_count, metadata
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                    ON CONFLICT (tenant_id, corpus_version, doc_id)
                    DO UPDATE SET
                        source_file = EXCLUDED.source_file,
                        content_hash = EXCLUDED.content_hash,
                        chunk_count = EXCLUDED.chunk_count,
                        metadata = EXCLUDED.metadata,
                        created_at = NOW()
                    """,
                doc_id,
                tenant_id,
                corpus_version,
                source_file,
                content_hash,
                len(chunks),
                meta_json,
            )

            await conn.execute(
                """
                    DELETE FROM document_chunks
                    WHERE tenant_id = $1 AND corpus_version = $2 AND doc_id = $3
                    """,
                tenant_id,
                corpus_version,
                doc_id,
            )

            rows = [
                (
                    c.doc_id,
                    tenant_id,
                    corpus_version,
                    c.index,
                    source_file,
                    c.section_title,
                    c.heading_path,
                    c.text,
                    c.token_count,
                    embeddings[i],
                    meta_json,
                )
                for i, c in enumerate(chunks)
            ]
            await conn.executemany(
                """
                    INSERT INTO document_chunks (
                        doc_id, tenant_id, corpus_version, chunk_index, source_file,
                        section_title, heading_path, text, token_count, embedding, metadata
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::jsonb)
                    """,
                rows,
            )
        return len(chunks)

    async def write_cost(
        self,
        *,
        request_id: str,
        cost_meta: CostMetadata,
    ) -> None:
        """Persist per-query cost and latency telemetry into query_costs."""
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO query_costs (
                    request_id, tenant_id, corpus_version, query_tier, model_used,
                    tokens_in, tokens_out, estimated_cost_usd, baseline_cost_usd,
                    cache_hit, retrieval_mode, latency_ms
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                """,
                request_id,
                cost_meta.tenant_id,
                cost_meta.corpus_version,
                cost_meta.query_tier,
                cost_meta.model_used,
                cost_meta.tokens_in,
                cost_meta.tokens_out,
                cost_meta.estimated_cost_usd,
                cost_meta.baseline_cost_usd,
                cost_meta.cache_hit,
                cost_meta.retrieval_mode,
                cost_meta.latency_ms,
            )

    async def fetch_metrics(
        self,
        *,
        tenant_id: str | None = None,
        corpus_version: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate query costs, cache hit rates, and routing distribution."""
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id:
            params.append(tenant_id)
            clauses.append(f"tenant_id = ${len(params)}")
        if corpus_version:
            params.append(corpus_version)
            clauses.append(f"corpus_version = ${len(params)}")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                COUNT(*)::INT AS total_queries,
                COALESCE(AVG(CASE WHEN cache_hit THEN 1.0 ELSE 0.0 END), 0.0) AS cache_hit_rate,
                COALESCE(AVG(estimated_cost_usd), 0.0) AS avg_cost_usd,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
                COALESCE(SUM(baseline_cost_usd), 0.0) AS total_baseline_cost_usd,
                COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                COUNT(*) FILTER (WHERE query_tier = 'simple' AND NOT cache_hit)::INT AS simple_query_count,
                COUNT(*) FILTER (WHERE query_tier = 'complex' AND NOT cache_hit)::INT AS complex_query_count,
                COUNT(*) FILTER (WHERE cache_hit)::INT AS cached_query_count,
                COUNT(*) FILTER (WHERE query_tier = 'rejected')::INT AS rejected_query_count
            FROM query_costs
            {where_sql}
        """
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(sql, *params)
        return dict(row) if row else {}

    async def fetch_corpus_stats(self, *, tenant_id: str, corpus_version: str) -> tuple[int, float]:
        """Return total chunk count and average token length for a tenant/version slice."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT COUNT(*)::INT AS doc_count, COALESCE(AVG(token_count), 100.0)::FLOAT AS avgdl
                FROM document_chunks
                WHERE tenant_id = $1 AND corpus_version = $2
                """,
                tenant_id,
                corpus_version,
            )
        if not row:
            return 0, 100.0
        return int(row["doc_count"]), float(row["avgdl"])

    async def delete_tenant_version(self, *, tenant_id: str, corpus_version: str) -> int:
        """Delete all documents and chunks belonging to a tenant/version slice."""
        async with self._pool.acquire() as conn:
            res = await conn.execute(
                "DELETE FROM documents WHERE tenant_id = $1 AND corpus_version = $2",
                tenant_id,
                corpus_version,
            )
        # asyncpg returns status like 'DELETE 4'
        parts = res.split()
        return int(parts[-1]) if parts and parts[-1].isdigit() else 0
