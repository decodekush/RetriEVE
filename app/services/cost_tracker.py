from __future__ import annotations

from app.config import cfg
from app.db.postgres import PostgresStore
from app.models.schemas import CostMetadata
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Cost per 1K tokens (USD). Local Ollama models carry cloud-equivalent tier rates
# so routing savings remain measurable alongside live Gemini API runs.
COST_PER_1K_TOKENS: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"in": 0.00015, "out": 0.0006},
    "gemini-2.5-pro": {"in": 0.00125, "out": 0.0100},
    "gemini-1.5-flash": {"in": 0.000075, "out": 0.0003},
    "gemini-1.5-pro": {"in": 0.00125, "out": 0.0050},
    "gemini-flash": {"in": 0.00015, "out": 0.0006},
    "gemini-pro": {"in": 0.00125, "out": 0.0100},
    "qwen2.5-coder:3b": {"in": 0.00010, "out": 0.0004},
    "su_robin/gemma-4-E4B-it-Q4_K_M:latest": {"in": 0.00040, "out": 0.0016},
    "fervent_mcclintock/deepseek-r1-0528-qwen3-8b:Q5_K_XL": {"in": 0.00125, "out": 0.0050},
    "mock-simple": {"in": 0.00015, "out": 0.0006},
    "mock-complex": {"in": 0.00125, "out": 0.0100},
    "short-circuit": {"in": 0.0, "out": 0.0},
}

_DEFAULT_COMPLEX_RATES = {"in": 0.00125, "out": 0.0100}


def calculate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Return estimated USD cost for a single inference call."""
    rates = COST_PER_1K_TOKENS.get(model)
    if rates is None:
        logger.warning("unknown model for cost calculation", extra={"model": model})
        return 0.0
    return round((tokens_in / 1000.0) * rates["in"] + (tokens_out / 1000.0) * rates["out"], 8)


def calculate_baseline_cost(tokens_in: int, tokens_out: int, complex_model: str | None = None) -> float:
    """Compute counterfactual USD cost if query had used the unrouted complex model."""
    target = complex_model or (
        cfg.COMPLEX_MODEL if cfg.GEMINI_API_KEY else cfg.OLLAMA_COMPLEX_MODEL
    )
    rates = COST_PER_1K_TOKENS.get(target, _DEFAULT_COMPLEX_RATES)
    return round((tokens_in / 1000.0) * rates["in"] + (tokens_out / 1000.0) * rates["out"], 8)


async def write_cost(
    request_id: str,
    cost_metadata: CostMetadata,
    store: PostgresStore,
) -> None:
    """Persist cost record to PostgreSQL; non-fatal on transient errors."""
    try:
        await store.write_cost(request_id=request_id, cost_meta=cost_metadata)
    except Exception as exc:
        logger.error(
            f"failed to write cost record: {exc}",
            extra={"request_id": request_id, "model": cost_metadata.model_used},
        )
