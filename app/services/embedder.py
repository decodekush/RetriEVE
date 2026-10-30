from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from app.config import cfg
from app.utils.logger import get_logger

logger = get_logger(__name__)

_BATCH_LIMIT = 100
_GEMINI_EMBED_MODEL = "gemini-embedding-001"
_BACKOFF = (0.5, 1.5, 3.0)
_TOKEN_RE = re.compile(r"[a-z0-9_.-]+")


class EmbeddingError(RuntimeError):
    """Raised when an embedding batch fails after retries."""


def _hash_embed(text: str, dims: int) -> list[float]:
    """Deterministic unit-norm bag-of-ngrams vector for offline unit tests."""
    vec = np.zeros(dims, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower()) or ["empty"]
    features: list[str] = list(tokens)
    for idx in range(len(tokens) - 1):
        features.append(f"{tokens[idx]}_{tokens[idx + 1]}")
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


class Embedder:
    """Multi-provider 768-dim text embedder supporting Gemini, FastEmbed ONNX, and hash fallback."""

    def __init__(
        self,
        provider: str | None = None,
        dims: int | None = None,
    ) -> None:
        self._dims = dims or cfg.EMBEDDING_DIMS
        requested = provider or cfg.EMBEDDING_PROVIDER
        if requested == "auto":
            self._provider = "gemini" if cfg.GEMINI_API_KEY else "fastembed"
        else:
            self._provider = requested

        self._genai_client: genai.Client | None = None
        self._fastembed_model: Any = None

        if self._provider == "gemini":
            if not cfg.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY required for gemini embedding provider")
            self._genai_client = genai.Client(api_key=cfg.GEMINI_API_KEY)
        elif self._provider == "fastembed":
            from fastembed import TextEmbedding

            self._fastembed_model = TextEmbedding(
                model_name=cfg.EMBEDDING_MODEL,
                cache_dir=cfg.FASTEMBED_CACHE_DIR,
            )
        elif self._provider != "hash":
            raise ValueError(f"unsupported embedding provider: {self._provider}")

        logger.info("embedder configured", extra={"provider": self._provider, "dims": self._dims})

    @property
    def provider(self) -> str:
        """Active embedding provider name."""
        return self._provider

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed input texts into normalized vectors in batches."""
        if not texts:
            return []

        if self._provider == "hash":
            return [_hash_embed(t, self._dims) for t in texts]

        all_vectors: list[list[float]] = []
        for idx in range(0, len(texts), _BATCH_LIMIT):
            batch = texts[idx : idx + _BATCH_LIMIT]
            vectors = await self._embed_batch_with_retry(batch, batch_start=idx)
            all_vectors.extend(vectors)
        return all_vectors

    async def _embed_batch_with_retry(
        self,
        batch: list[str],
        *,
        batch_start: int,
    ) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt, delay in enumerate(_BACKOFF, start=1):
            try:
                return await asyncio.to_thread(self._call_provider, batch)
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "embedding batch failed, will retry",
                    extra={
                        "provider": self._provider,
                        "attempt": attempt,
                        "batch_start": batch_start,
                        "error": str(exc),
                    },
                )
                await asyncio.sleep(delay)

        raise EmbeddingError(
            f"failed to embed batch at {batch_start} via {self._provider}: {last_exc}"
        ) from last_exc

    def _call_provider(self, batch: list[str]) -> list[list[float]]:
        if self._provider == "fastembed":
            assert self._fastembed_model is not None
            raw_vecs = list(self._fastembed_model.embed(batch))
            normalized: list[list[float]] = []
            for arr in raw_vecs:
                vec = np.asarray(arr, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec /= norm
                normalized.append(vec.tolist())
            return normalized

        assert self._genai_client is not None
        resp = self._genai_client.models.embed_content(
            model=_GEMINI_EMBED_MODEL,
            contents=batch,  # type: ignore[arg-type]
            config=types.EmbedContentConfig(output_dimensionality=self._dims),
        )
        return [list(emb.values) for emb in (resp.embeddings or []) if emb.values is not None]
