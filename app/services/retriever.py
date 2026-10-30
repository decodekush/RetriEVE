from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from typing import Any

import asyncpg

from app.config import cfg
from app.models.schemas import RetrievedChunk
from app.services.reranker import DynamicReranker
from app.utils.logger import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.-]+")
_FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "what", "when", "where", "which", "who", "why", "with",
    }
)


def _query_terms(query: str) -> list[str]:
    """Extract clean alphanumeric/technical terms for lexical matching."""
    terms: list[str] = []
    for raw in _TOKEN_RE.findall(query.lower()):
        cleaned = raw.strip(".-_")
        if len(cleaned) >= 2 and cleaned not in _FTS_STOPWORDS:
            terms.append(cleaned)
    return list(dict.fromkeys(terms))


def _build_or_tsquery(terms: list[str]) -> str:
    """Build safe PostgreSQL OR tsquery string by splitting compound tokens."""
    lexemes: list[str] = []
    for tok in terms:
        for part in re.split(r"[^a-z0-9]+", tok):
            if len(part) >= 2 and part not in _FTS_STOPWORDS:
                lexemes.append(part)
    deduped = list(dict.fromkeys(lexemes))
    return " | ".join(deduped)


def compute_okapi_bm25(
    *,
    query_terms: list[str],
    candidates: list[dict[str, Any]],
    corpus_size: int,
    avgdl: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[dict[str, Any], float]]:
    """Score candidate chunks using Okapi BM25 with section-title boost."""
    if not query_terms or not candidates:
        return []

    n_docs = max(corpus_size, len(candidates), 1)
    safe_avgdl = max(avgdl, 1.0)

    doc_freqs: Counter[str] = Counter()
    doc_token_counts: list[tuple[dict[str, Any], Counter[str], Counter[str], int]] = []

    for row in candidates:
        body_tokens = _TOKEN_RE.findall((row.get("text") or "").lower())
        title_tokens = _TOKEN_RE.findall((row.get("section_title") or "").lower())
        body_tf = Counter(body_tokens)
        title_tf = Counter(title_tokens)
        dl = max(int(row.get("token_count") or len(body_tokens) or 1), 1)
        seen = set(body_tf.keys()) | set(title_tf.keys())
        for term in query_terms:
            if term in seen:
                doc_freqs[term] += 1
        doc_token_counts.append((row, body_tf, title_tf, dl))

    scored: list[tuple[dict[str, Any], float]] = []
    for row, body_tf, title_tf, dl in doc_token_counts:
        total_score = 0.0
        for term in query_terms:
            tf = float(body_tf.get(term, 0)) + 1.5 * float(title_tf.get(term, 0))
            if tf <= 0.0:
                continue
            df = int(row.get("term_df", {}).get(term, doc_freqs.get(term, 1)))
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / safe_avgdl))
            total_score += idf * ((tf * (k1 + 1.0)) / denom)
        if total_score > 0.0:
            scored.append((row, total_score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def fuse_rrf(
    *,
    dense_rows: list[dict[str, Any]],
    bm25_rows: list[tuple[dict[str, Any], float]],
    rrf_k: int = 60,
    w_dense: float = 0.55,
    w_bm25: float = 0.45,
) -> list[RetrievedChunk]:
    """Fuse dense pgvector and lexical BM25 rankings via Reciprocal Rank Fusion."""
    merged: dict[tuple[str, int], dict[str, Any]] = {}

    for rank, row in enumerate(dense_rows, start=1):
        key = (row["doc_id"], int(row["chunk_index"]))
        entry = merged.setdefault(key, dict(row))
        entry["dense_score"] = float(row.get("dense_score", 0.0))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (w_dense / (rrf_k + rank))

    for rank, (row, bm25_val) in enumerate(bm25_rows, start=1):
        key = (row["doc_id"], int(row["chunk_index"]))
        entry = merged.setdefault(key, dict(row))
        entry["bm25_score"] = float(bm25_val)
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (w_bm25 / (rrf_k + rank))

    chunks = [
        RetrievedChunk(
            doc_id=item["doc_id"],
            chunk_index=int(item["chunk_index"]),
            score=round(float(item.get("rrf_score", 0.0)), 6),
            text=item["text"],
            source_file=item["source_file"],
            tenant_id=item.get("tenant_id", "default"),
            corpus_version=item.get("corpus_version", "v1.0"),
            section_title=item.get("section_title", ""),
            heading_path=item.get("heading_path", ""),
            dense_score=round(float(item.get("dense_score", 0.0)), 6),
            bm25_score=round(float(item.get("bm25_score", 0.0)), 6),
            rrf_score=round(float(item.get("rrf_score", 0.0)), 6),
            rerank_score=0.0,
        )
        for item in merged.values()
    ]
    chunks.sort(key=lambda c: c.rrf_score, reverse=True)
    return chunks


class HybridRetriever:
    """Hybrid pgvector + dual-channel Okapi BM25 retriever with parallel arms and reranking."""

    def __init__(self, pool: asyncpg.Pool, reranker: DynamicReranker | None = None) -> None:
        self._pool = pool
        self._reranker = reranker or DynamicReranker()

    async def _dense_search(
        self,
        *,
        embedding: list[float],
        tenant_id: str,
        corpus_version: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        async with self._pool.acquire() as conn, conn.transaction():
            await conn.execute(f"SET LOCAL hnsw.ef_search = {int(cfg.HNSW_EF_SEARCH)}")
            rows = await conn.fetch(
                """
                SELECT
                    doc_id,
                    chunk_index,
                    source_file,
                    tenant_id,
                    corpus_version,
                    section_title,
                    heading_path,
                    text,
                    token_count,
                    GREATEST(0.0, 1.0 - (embedding <=> $1::vector)) AS dense_score
                FROM document_chunks
                WHERE tenant_id = $2 AND corpus_version = $3
                ORDER BY embedding <=> $1::vector ASC
                LIMIT $4
                """,
                embedding,
                tenant_id,
                corpus_version,
                limit,
            )
        return [dict(r) for r in rows]

    async def _bm25_search(
        self,
        *,
        query: str,
        tenant_id: str,
        corpus_version: str,
        limit: int,
    ) -> list[tuple[dict[str, Any], float]]:
        terms = _query_terms(query)
        tsq = _build_or_tsquery(terms)
        if not tsq:
            return []

        candidate_limit = max(limit * 3, 60)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                WITH slice_stats AS (
                    SELECT
                        COUNT(*)::INT AS n_docs,
                        COALESCE(AVG(token_count), 100.0)::FLOAT AS avgdl
                    FROM document_chunks
                    WHERE tenant_id = $1 AND corpus_version = $2
                )
                SELECT
                    c.doc_id,
                    c.chunk_index,
                    c.source_file,
                    c.tenant_id,
                    c.corpus_version,
                    c.section_title,
                    c.heading_path,
                    c.text,
                    c.token_count,
                    s.n_docs,
                    s.avgdl,
                    GREATEST(
                        ts_rank_cd(c.tsv, to_tsquery('english', $3)),
                        ts_rank_cd(c.tsv_simple, to_tsquery('simple', $3)) * 1.25
                    ) AS ts_score
                FROM document_chunks c
                CROSS JOIN slice_stats s
                WHERE c.tenant_id = $1
                  AND c.corpus_version = $2
                  AND (
                      c.tsv @@ to_tsquery('english', $3)
                      OR c.tsv_simple @@ to_tsquery('simple', $3)
                  )
                ORDER BY ts_score DESC
                LIMIT $4
                """,
                tenant_id,
                corpus_version,
                tsq,
                candidate_limit,
            )

        if not rows:
            return []

        n_docs = int(rows[0]["n_docs"])
        avgdl = float(rows[0]["avgdl"])
        candidates = [dict(r) for r in rows]
        bm25_ranked = compute_okapi_bm25(
            query_terms=terms,
            candidates=candidates,
            corpus_size=n_docs,
            avgdl=avgdl,
            k1=cfg.BM25_K1,
            b=cfg.BM25_B,
        )
        return bm25_ranked[:limit]

    async def retrieve(
        self,
        *,
        query: str,
        embedding: list[float],
        top_k: int,
        tenant_id: str = "default",
        corpus_version: str = "v1.0",
        retrieval_mode: str = "hybrid_rrf",
        intent: str = "factual",
    ) -> list[RetrievedChunk]:
        """Run dense, lexical BM25, or parallel hybrid RRF retrieval followed by reranking."""
        if retrieval_mode == "dense":
            dense_rows = await self._dense_search(
                embedding=embedding,
                tenant_id=tenant_id,
                corpus_version=corpus_version,
                limit=top_k,
            )
            return [
                RetrievedChunk(
                    doc_id=r["doc_id"],
                    chunk_index=int(r["chunk_index"]),
                    score=round(float(r["dense_score"]), 6),
                    text=r["text"],
                    source_file=r["source_file"],
                    tenant_id=r["tenant_id"],
                    corpus_version=r["corpus_version"],
                    section_title=r["section_title"],
                    heading_path=r["heading_path"],
                    dense_score=round(float(r["dense_score"]), 6),
                )
                for r in dense_rows
            ]

        if retrieval_mode == "bm25":
            bm25_rows = await self._bm25_search(
                query=query,
                tenant_id=tenant_id,
                corpus_version=corpus_version,
                limit=top_k,
            )
            return [
                RetrievedChunk(
                    doc_id=r["doc_id"],
                    chunk_index=int(r["chunk_index"]),
                    score=round(float(score), 6),
                    text=r["text"],
                    source_file=r["source_file"],
                    tenant_id=r["tenant_id"],
                    corpus_version=r["corpus_version"],
                    section_title=r["section_title"],
                    heading_path=r["heading_path"],
                    bm25_score=round(float(score), 6),
                )
                for r, score in bm25_rows
            ]

        dense_k = max(cfg.RETRIEVAL_DENSE_K, top_k * 4)
        bm25_k = max(cfg.RETRIEVAL_BM25_K, top_k * 4)

        dense_rows, bm25_rows = await asyncio.gather(
            self._dense_search(
                embedding=embedding,
                tenant_id=tenant_id,
                corpus_version=corpus_version,
                limit=dense_k,
            ),
            self._bm25_search(
                query=query,
                tenant_id=tenant_id,
                corpus_version=corpus_version,
                limit=bm25_k,
            ),
        )

        fused = fuse_rrf(
            dense_rows=dense_rows,
            bm25_rows=bm25_rows,
            rrf_k=cfg.RRF_K,
            w_dense=cfg.RRF_DENSE_WEIGHT,
            w_bm25=cfg.RRF_BM25_WEIGHT,
        )
        reranked = await self._reranker.rerank(
            query,
            fused[: max(top_k * 4, 20)],
            top_k=top_k,
            intent=intent,
            tenant_id=tenant_id,
            corpus_version=corpus_version,
        )
        logger.info(
            "hybrid retrieval complete",
            extra={
                "tenant_id": tenant_id,
                "corpus_version": corpus_version,
                "dense_hits": len(dense_rows),
                "bm25_hits": len(bm25_rows),
                "fused": len(fused),
                "returned": len(reranked),
            },
        )
        return reranked
