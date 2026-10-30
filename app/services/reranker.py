from __future__ import annotations

import asyncio
import math
import re
from typing import Any

from app.config import cfg
from app.models.schemas import RetrievedChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.-]+")
_VERSION_RE = re.compile(r"\bv?\d+(?:\.\d+)+\b", re.IGNORECASE)
_CODE_SYM_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b|--[a-z0-9-]+|[a-z]+_[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "what", "when", "where", "which", "who", "why", "with",
        "will", "would", "should", "could", "have", "has", "was", "were",
    }
)


def _content_tokens(text: str) -> list[str]:
    return [
        tok.lower().strip(".-_")
        for tok in _TOKEN_RE.findall(text)
        if len(tok.strip(".-_")) > 1 and tok.lower().strip(".-_") not in _STOPWORDS
    ]


def _sigmoid(val: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, val))))


def specific_grounding_ratio(
    query: str,
    chunk: RetrievedChunk,
    *,
    tenant_id: str = "default",
    corpus_version: str = "v1.0",
) -> float:
    """Measure non-boilerplate query token coverage inside candidate chunk text and title."""
    boilerplate = {
        tenant_id.lower(),
        corpus_version.lower(),
        corpus_version.lower().lstrip("v"),
        "v1",
        "v2",
    }
    q_terms = [tok for tok in dict.fromkeys(_content_tokens(query)) if tok not in boilerplate]
    if not q_terms:
        return 0.0

    doc_tokens = set(_content_tokens(f"{chunk.section_title} {chunk.text}"))
    doc_lower = f"{chunk.section_title} {chunk.text}".lower()

    matched = 0
    for term in q_terms:
        if term in doc_tokens or term in doc_lower or len(term) >= 5 and any(dt.startswith(term[:4]) for dt in doc_tokens if len(dt) >= 5):
            matched += 1
    return matched / len(q_terms)


def has_grounded_support(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    tenant_id: str = "default",
    corpus_version: str = "v1.0",
) -> bool:
    """Abstention gate preventing LLM calls when retrieved context lacks topic grounding."""
    if not chunks:
        return False

    q_symbols = set(_CODE_SYM_RE.findall(query))
    if q_symbols and any(sym in chunk.text for chunk in chunks[:3] for sym in q_symbols):
        return True

    best_score = max(c.score for c in chunks)
    best_bm25 = max(c.bm25_score for c in chunks)
    best_grounding = max(
        specific_grounding_ratio(query, c, tenant_id=tenant_id, corpus_version=corpus_version)
        for c in chunks[:3]
    )

    if best_score >= 0.65:
        return True
    if best_score >= 0.49 and best_grounding >= 0.30:
        return True
    if best_score < cfg.MIN_RETRIEVAL_SCORE:
        return False
    return best_grounding >= 0.34 or best_bm25 >= 4.0


class DynamicReranker:
    """Scale-preserving hybrid reranker blending cross-encoder semantics with exact technical signals."""

    def __init__(self, mode: str | None = None) -> None:
        self._mode = mode or cfg.RERANKER_MODE
        self._cross_encoder: Any = None
        if self._mode == "cross_encoder":
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._cross_encoder = TextCrossEncoder(
                model_name=cfg.CROSS_ENCODER_MODEL,
                cache_dir=cfg.FASTEMBED_CACHE_DIR,
            )
            logger.info(
                "cross-encoder reranker loaded",
                extra={"model": cfg.CROSS_ENCODER_MODEL},
            )

    def _feature_scores(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        intent: str,
        *,
        tenant_id: str = "default",
        corpus_version: str = "v1.0",
    ) -> list[tuple[float, RetrievedChunk]]:
        q_tokens = _content_tokens(query)
        q_set = set(q_tokens)
        q_bigrams = {f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)}
        q_versions = set(_VERSION_RE.findall(query.lower()))
        q_symbols = set(_CODE_SYM_RE.findall(query))

        # Absolute scale ceiling for RRF = sum(weights) / (rrf_k + 1)
        rrf_ceiling = max((cfg.RRF_DENSE_WEIGHT + cfg.RRF_BM25_WEIGHT) / (cfg.RRF_K + 1), 1e-6)

        has_identifiers = bool(q_versions or q_symbols)
        if intent in ("version_specific", "code_lookup") or has_identifiers:
            w_rrf, w_dense, w_bm25, w_cov, w_title, w_sym = 0.22, 0.18, 0.22, 0.18, 0.10, 0.10
        elif intent in ("comparative", "troubleshooting", "multi_hop"):
            w_rrf, w_dense, w_bm25, w_cov, w_title, w_sym = 0.25, 0.28, 0.17, 0.15, 0.10, 0.05
        else:
            w_rrf, w_dense, w_bm25, w_cov, w_title, w_sym = 0.25, 0.30, 0.15, 0.15, 0.10, 0.05

        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in chunks:
            doc_lower = chunk.text.lower()
            title_set = set(_content_tokens(chunk.section_title))

            grounding = specific_grounding_ratio(
                query, chunk, tenant_id=tenant_id, corpus_version=corpus_version
            )
            bigram_hits = sum(1 for bg in q_bigrams if bg in doc_lower)
            bigram_ratio = (bigram_hits / len(q_bigrams)) if q_bigrams else grounding
            title_overlap = (len(q_set & title_set) / len(q_set)) if q_set else 0.0

            sym_hits = 0
            sym_total = len(q_versions) + len(q_symbols)
            for ver in q_versions:
                if ver in doc_lower:
                    sym_hits += 1
            for sym in q_symbols:
                if sym in chunk.text:
                    sym_hits += 1
            sym_ratio = (sym_hits / sym_total) if sym_total else 0.0

            # Scale-preserving bounded saturation (never inflates low-confidence OOC batches)
            sat_rrf = min(1.0, chunk.rrf_score / rrf_ceiling)
            sat_bm25 = chunk.bm25_score / (chunk.bm25_score + 4.0) if chunk.bm25_score > 0 else 0.0
            lex_signal = 0.65 * grounding + 0.35 * bigram_ratio

            final = (
                w_rrf * sat_rrf
                + w_dense * max(0.0, chunk.dense_score)
                + w_bm25 * sat_bm25
                + w_cov * lex_signal
                + w_title * title_overlap
                + w_sym * sym_ratio
            )
            scored.append((final, chunk))

        return scored

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int,
        intent: str = "factual",
        tenant_id: str = "default",
        corpus_version: str = "v1.0",
    ) -> list[RetrievedChunk]:
        """Rerank fused candidates and assign unnormalized confidence score."""
        if not chunks:
            return []

        if self._mode == "none":
            return chunks[:top_k]

        feature_pairs = self._feature_scores(
            query,
            chunks,
            intent,
            tenant_id=tenant_id,
            corpus_version=corpus_version,
        )

        if self._mode == "cross_encoder" and self._cross_encoder is not None:
            texts = [c.text for c in chunks]
            raw_ce = await asyncio.to_thread(
                lambda: list(self._cross_encoder.rerank(query, texts))
            )
            ce_probs = [_sigmoid(float(logit)) for logit in raw_ce]
            reranked: list[RetrievedChunk] = []
            for idx, (feat_score, chunk) in enumerate(feature_pairs):
                blended = 0.60 * ce_probs[idx] + 0.40 * feat_score
                reranked.append(
                    chunk.model_copy(
                        update={"rerank_score": round(blended, 6), "score": round(blended, 6)}
                    )
                )
        else:
            reranked = [
                chunk.model_copy(
                    update={"rerank_score": round(feat_score, 6), "score": round(feat_score, 6)}
                )
                for feat_score, chunk in feature_pairs
            ]

        reranked.sort(key=lambda item: item.rerank_score, reverse=True)
        return reranked[:top_k]
