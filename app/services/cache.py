from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import redis.asyncio as aioredis

from app.config import cfg
from app.models.schemas import CacheResult, CostMetadata, RetrievedChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)

_KEY_ROOT = "rag:cache:v3"


def _cosine(vec_a: list[float] | np.ndarray, vec_b: list[float] | np.ndarray) -> float:
    va = np.asarray(vec_a, dtype=np.float32)
    vb = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom else 0.0


def _sanitize_ns(value: str) -> str:
    return value.strip().replace(":", "_") or "default"


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().strip().split())


class SemanticCache:
    """Two-tier tenant- and version-aware Redis cache with pipelined BLAS cosine and O(1) epochs."""

    def __init__(self, client: aioredis.Redis) -> None:
        self._r = client

    def _epoch_key(self, tenant_id: str, corpus_version: str) -> str:
        return f"{_KEY_ROOT}:epoch:{_sanitize_ns(tenant_id)}:{_sanitize_ns(corpus_version)}"

    def _versions_key(self, tenant_id: str) -> str:
        return f"{_KEY_ROOT}:versions:{_sanitize_ns(tenant_id)}"

    async def _get_epoch(self, tenant_id: str, corpus_version: str) -> int:
        raw = await self._r.get(self._epoch_key(tenant_id, corpus_version))
        if raw is None:
            return 0
        try:
            return int(raw.decode() if isinstance(raw, bytes) else raw)
        except ValueError:
            return 0

    def _index_key(self, tenant_id: str, corpus_version: str, epoch: int) -> str:
        t = _sanitize_ns(tenant_id)
        v = _sanitize_ns(corpus_version)
        return f"{_KEY_ROOT}:{t}:{v}:e{epoch}:idx"

    def _entry_key(self, tenant_id: str, corpus_version: str, epoch: int, entry_id: str) -> str:
        t = _sanitize_ns(tenant_id)
        v = _sanitize_ns(corpus_version)
        return f"{_KEY_ROOT}:{t}:{v}:e{epoch}:entry:{entry_id}"

    def _exact_key(self, tenant_id: str, corpus_version: str, epoch: int, query: str) -> str:
        t = _sanitize_ns(tenant_id)
        v = _sanitize_ns(corpus_version)
        digest = hashlib.sha256(_normalize_query(query).encode("utf-8")).hexdigest()[:24]
        return f"{_KEY_ROOT}:{t}:{v}:e{epoch}:exact:{digest}"

    async def get_exact(
        self,
        query_text: str,
        *,
        tenant_id: str = "default",
        corpus_version: str = "v1.0",
    ) -> CacheResult | None:
        """L1 O(1) exact-query SHA-256 lookup executed BEFORE neural embedding."""
        if not cfg.CACHE_EXACT_MATCH_ENABLED or not query_text.strip():
            return None

        epoch = await self._get_epoch(tenant_id, corpus_version)
        exact_key = self._exact_key(tenant_id, corpus_version, epoch, query_text)
        exact_entry_id = await self._r.get(exact_key)
        if not exact_entry_id:
            return None

        eid = exact_entry_id.decode() if isinstance(exact_entry_id, bytes) else str(exact_entry_id)
        fields = await self._r.hgetall(self._entry_key(tenant_id, corpus_version, epoch, eid))
        if not fields:
            return None

        return self._hydrate_hit(fields, similarity=1.0, match_type="exact")

    async def get_semantic(
        self,
        query_embedding: list[float],
        *,
        tenant_id: str = "default",
        corpus_version: str = "v1.0",
    ) -> CacheResult | None:
        """L2 vectorized semantic lookup using single Redis pipeline + BLAS matrix dot product."""
        epoch = await self._get_epoch(tenant_id, corpus_version)
        idx_key = self._index_key(tenant_id, corpus_version, epoch)
        entry_ids = await self._r.smembers(idx_key)
        if not entry_ids:
            return None

        candidate_ids = [
            raw_id.decode() if isinstance(raw_id, bytes) else str(raw_id)
            for raw_id in list(entry_ids)[: cfg.CACHE_MAX_SCAN_ENTRIES]
        ]
        candidate_keys = [
            self._entry_key(tenant_id, corpus_version, epoch, eid) for eid in candidate_ids
        ]

        async with self._r.pipeline(transaction=False) as pipe:
            for ekey in candidate_keys:
                pipe.hget(ekey, "embedding")
            raw_embs = await pipe.execute()

        valid_keys: list[str] = []
        valid_vecs: list[np.ndarray] = []
        stale_ids: list[str] = []
        expected_bytes = len(query_embedding) * 4

        for eid, ekey, raw_emb in zip(candidate_ids, candidate_keys, raw_embs, strict=True):
            if isinstance(raw_emb, (bytes, bytearray, memoryview)) and len(raw_emb) == expected_bytes:
                valid_keys.append(ekey)
                valid_vecs.append(np.frombuffer(raw_emb, dtype=np.float32))
            else:
                stale_ids.append(eid)

        if stale_ids:
            await self._r.srem(idx_key, *stale_ids)

        if not valid_vecs:
            return None

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return None

        matrix = np.vstack(valid_vecs)
        row_norms = np.linalg.norm(matrix, axis=1) * q_norm
        dots = matrix @ q_vec
        scores = np.where(row_norms > 0.0, dots / row_norms, 0.0)

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score < cfg.CACHE_SIMILARITY_THRESHOLD:
            return None

        best_key = valid_keys[best_idx]
        fields = await self._r.hgetall(best_key)
        if not fields:
            return None

        logger.info(
            "semantic cache hit",
            extra={
                "tenant_id": tenant_id,
                "corpus_version": corpus_version,
                "epoch": epoch,
                "score": round(best_score, 4),
            },
        )
        return self._hydrate_hit(fields, similarity=best_score, match_type="semantic")

    async def get(
        self,
        query_embedding: list[float],
        *,
        tenant_id: str = "default",
        corpus_version: str = "v1.0",
        query_text: str | None = None,
    ) -> CacheResult | None:
        """Execute L1 exact lookup followed by L2 pipelined semantic lookup."""
        if query_text:
            exact = await self.get_exact(
                query_text,
                tenant_id=tenant_id,
                corpus_version=corpus_version,
            )
            if exact is not None:
                return exact
        return await self.get_semantic(
            query_embedding,
            tenant_id=tenant_id,
            corpus_version=corpus_version,
        )

    def _hydrate_hit(
        self,
        fields: dict[bytes | str, bytes | str],
        *,
        similarity: float,
        match_type: str,
    ) -> CacheResult:
        def _val(field_name: str) -> str:
            raw = fields.get(field_name.encode()) or fields.get(field_name) or b""
            return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)

        cost_meta = CostMetadata(**json.loads(_val("cost_metadata")))
        cited_raw = _val("cited_chunks")
        cited = [RetrievedChunk(**item) for item in json.loads(cited_raw)] if cited_raw else []
        resolved_type: Literal["exact", "semantic"] = "exact" if match_type == "exact" else "semantic"

        return CacheResult(
            answer=_val("answer"),
            cited_chunks=cited,
            cost_metadata=cost_meta,
            cache_hit=True,
            similarity=round(similarity, 4),
            match_type=resolved_type,
        )

    async def set(
        self,
        query_embedding: list[float],
        answer: str,
        cost_metadata: CostMetadata,
        *,
        tenant_id: str = "default",
        corpus_version: str = "v1.0",
        query_text: str | None = None,
        cited_chunks: list[RetrievedChunk] | None = None,
    ) -> None:
        """Store answer, citations, and packed float32 vector in epoch-scoped Redis namespace."""
        epoch = await self._get_epoch(tenant_id, corpus_version)
        entry_id = uuid.uuid4().hex
        idx_key = self._index_key(tenant_id, corpus_version, epoch)
        entry_key = self._entry_key(tenant_id, corpus_version, epoch, entry_id)

        emb_bytes = np.asarray(query_embedding, dtype=np.float32).tobytes()
        cited_json = json.dumps([c.model_dump() for c in (cited_chunks or [])])

        payload: dict[bytes | str, bytes | bytearray | memoryview[int] | str | int | float] = {
            "tenant_id": tenant_id,
            "corpus_version": corpus_version,
            "answer": answer,
            "cited_chunks": cited_json,
            "cost_metadata": cost_metadata.model_dump_json(),
            "embedding": emb_bytes,
            "created_at": datetime.now(UTC).isoformat(),
        }

        async with self._r.pipeline(transaction=False) as pipe:
            pipe.hset(entry_key, mapping=payload)  # type: ignore[arg-type]
            pipe.expire(entry_key, cfg.CACHE_TTL)
            pipe.sadd(idx_key, entry_id)
            pipe.expire(idx_key, cfg.CACHE_TTL)
            pipe.sadd(self._versions_key(tenant_id), corpus_version)
            if cfg.CACHE_EXACT_MATCH_ENABLED and query_text:
                exact_key = self._exact_key(tenant_id, corpus_version, epoch, query_text)
                pipe.set(exact_key, entry_id, ex=cfg.CACHE_TTL)
            await pipe.execute()

        logger.info(
            "semantic cache set",
            extra={
                "tenant_id": tenant_id,
                "corpus_version": corpus_version,
                "epoch": epoch,
                "ttl": cfg.CACHE_TTL,
            },
        )

    async def invalidate(
        self,
        *,
        tenant_id: str,
        corpus_version: str | None = None,
    ) -> int:
        """Invalidate tenant/version cache in O(1) via atomic Redis epoch increment."""
        if corpus_version:
            versions = [corpus_version]
        else:
            raw_versions = await self._r.smembers(self._versions_key(tenant_id))
            versions = [
                v.decode() if isinstance(v, bytes) else str(v) for v in raw_versions
            ] or [cfg.DEFAULT_CORPUS_VERSION]

        invalidated = 0
        for ver in versions:
            epoch = await self._get_epoch(tenant_id, ver)
            prev_idx = self._index_key(tenant_id, ver, epoch)
            invalidated += int(await self._r.scard(prev_idx))
            await self._r.incr(self._epoch_key(tenant_id, ver))

        logger.info(
            "semantic cache epoch bumped",
            extra={"tenant_id": tenant_id, "corpus_version": corpus_version, "invalidated": invalidated},
        )
        return invalidated
