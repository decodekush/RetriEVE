from __future__ import annotations

import re
from typing import Literal, cast

import tiktoken

from app.config import cfg
from app.models.schemas import ComplexityResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

_ENC = tiktoken.get_encoding("cl100k_base")

_COMPLEX_PHRASES = (
    "analyze",
    "compare",
    "contrast",
    "trade-off",
    "tradeoff",
    "difference between",
    "differences between",
    "pros and cons",
    "explain why",
    "root cause",
    "failure mode",
    "bottleneck",
    "architecture",
    "system design",
    "design a",
    "migration path",
    "migrate from",
    "breaking change",
    "breaking changes",
    "benchmark",
    "optimize",
    "interact with",
    "step-by-step",
    "end-to-end",
    "under load",
)

_SIMPLE_LEADERS = re.compile(
    r"^\s*(what is|what's|whats|what does|define|list|show|give me|which port|what port|what command|"
    r"what flag|default value|how to install|check)\b",
    re.IGNORECASE,
)
_VERSION_COMPARE_RE = re.compile(
    r"\b(?:between|from|versus|vs\.?)\s+v?\d+(?:\.\d+)*\s+(?:and|to|vs\.?|versus)\s+v?\d+(?:\.\d+)*\b"
    r"|\bversus\s+v?\d+(?:\.\d+)*\b",
    re.IGNORECASE,
)
_SQL_OR_BLOCK_RE = re.compile(
    r"```|traceback\b|sqlstate\b|select\s+.+\s+from\s+|--\s*error:",
    re.IGNORECASE | re.DOTALL,
)
_ERR_SYMBOL_RE = re.compile(r"\b[A-Z]{2,}_[A-Z0-9_]+\b|exception:|error:")
_MULTI_HOP_RE = re.compile(
    r"(?:\band\s+(?:why|how|when|what|which|where|whether)\b|\bvs\.?\b|\bversus\b|;\s*\w+)",
    re.IGNORECASE,
)


def classify(query: str) -> ComplexityResult:
    """Route query to simple or complex tier and detect intent without calling an LLM."""
    cleaned = query.strip()
    if not cleaned:
        return ComplexityResult(score=0.0, tier="simple", signals=["empty_query"], intent="factual")

    q_lower = cleaned.lower()
    score = 0.0
    signals: list[str] = []
    intent = "factual"

    token_count = len(_ENC.encode(cleaned))
    if token_count > 120:
        score += 0.50
        signals.append(f"token_count={token_count} > 120")
    elif token_count > 60:
        score += 0.25
        signals.append(f"token_count={token_count} > 60")

    matched_phrases = [phrase for phrase in _COMPLEX_PHRASES if phrase in q_lower]
    if matched_phrases:
        phrase_weight = 0.60 if len(matched_phrases) >= 2 else 0.45
        score += phrase_weight
        signals.append(f"complex_phrases={matched_phrases[:4]}")
        if any(
            p in matched_phrases
            for p in (
                "compare",
                "contrast",
                "difference between",
                "differences between",
                "pros and cons",
                "trade-off",
                "tradeoff",
            )
        ):
            intent = "comparative"
        elif any(p in matched_phrases for p in ("root cause", "failure mode", "bottleneck")):
            intent = "troubleshooting"

    if _VERSION_COMPARE_RE.search(cleaned):
        score += 0.45
        signals.append("version_diff_comparison")
        intent = "version_specific"
    elif re.search(r"\bv\d+(?:\.\d+)+\b", q_lower):
        intent = "version_specific"

    if _SQL_OR_BLOCK_RE.search(cleaned):
        score += 0.45
        signals.append("sql_or_code_analysis")
        if intent == "factual":
            intent = "code_lookup"
    elif _ERR_SYMBOL_RE.search(cleaned):
        score += 0.20
        signals.append("error_symbol")
        if intent == "factual":
            intent = "code_lookup"

    q_marks = len(re.findall(r"\?+", cleaned))
    if q_marks >= 2 or (_MULTI_HOP_RE.search(cleaned) and token_count >= 12):
        score += 0.45
        signals.append("multi_part_reasoning")
        if intent == "factual":
            intent = "multi_hop"

    # Dampen false positives on short single-fact lookups containing incidental words
    if (
        token_count <= 14
        and _SIMPLE_LEADERS.match(cleaned)
        and len(matched_phrases) <= 1
        and q_marks <= 1
        and not _VERSION_COMPARE_RE.search(cleaned)
        and not _MULTI_HOP_RE.search(cleaned)
        and not _SQL_OR_BLOCK_RE.search(cleaned)
    ):
        score = max(0.0, score - 0.25)
        signals.append("short_factual_dampener")

    score = round(min(max(score, 0.0), 1.0), 4)
    tier = cast(
        Literal["simple", "complex"],
        "complex" if score >= cfg.COMPLEXITY_THRESHOLD else "simple",
    )

    logger.info(
        "query classified",
        extra={"tier": tier, "score": score, "intent": intent, "signals": signals},
    )
    return ComplexityResult(score=score, tier=tier, signals=signals, intent=intent)
