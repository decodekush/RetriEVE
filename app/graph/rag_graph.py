from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.models.schemas import ComplexityResult, CostMetadata, RetrievedChunk
from app.services import classifier, cost_tracker, generator
from app.services.reranker import has_grounded_support
from app.services.retriever import HybridRetriever
from app.utils.logger import get_logger

logger = get_logger(__name__)


class RAGState(TypedDict):
    """Typed state flowing through the cost-aware RAG LangGraph."""

    query: str
    query_embedding: list[float]
    tenant_id: str
    corpus_version: str
    top_k: int
    retrieval_mode: str
    complexity: ComplexityResult | None
    retrieved_chunks: list[RetrievedChunk]
    answer: str
    cost_metadata: CostMetadata | None
    cache_hit: bool


def classify_node(state: RAGState) -> RAGState:
    """Route query to simple or complex tier via calibrated zero-LLM heuristics."""
    result = classifier.classify(state["query"])
    return {**state, "complexity": result}


def _route_after_retrieve(state: RAGState) -> str:
    if has_grounded_support(
        state["query"],
        state["retrieved_chunks"],
        tenant_id=state["tenant_id"],
        corpus_version=state["corpus_version"],
    ):
        return "generate"
    return "shortcircuit"


async def shortcircuit_node(state: RAGState) -> RAGState:
    """Skip LLM inference when no retrieved context clears calibrated grounding confidence."""
    cost_meta = CostMetadata(
        model_used="short-circuit",
        tokens_in=0,
        tokens_out=0,
        estimated_cost_usd=0.0,
        baseline_cost_usd=0.0,
        savings_usd=0.0,
        cache_hit=False,
        latency_ms=0.0,
        query_tier="rejected",
        tenant_id=state["tenant_id"],
        corpus_version=state["corpus_version"],
        retrieval_mode=state["retrieval_mode"],
    )
    logger.info(
        "insufficient context short-circuit",
        extra={"tenant_id": state["tenant_id"], "corpus_version": state["corpus_version"]},
    )
    return {**state, "answer": generator._INSUFFICIENT, "cost_metadata": cost_meta}


async def generate_node(state: RAGState) -> RAGState:
    """Invoke tier-appropriate LLM with grounded chunks and calculate counterfactual cost savings."""
    complexity = state["complexity"]
    tier = complexity.tier if complexity else "simple"
    model_name = generator.resolve_model_name(tier)
    complex_model = generator.resolve_model_name("complex")

    gen_response = await generator.generate(
        query=state["query"],
        chunks=state["retrieved_chunks"],
        model_name=model_name,
    )

    cost_usd = cost_tracker.calculate_cost(
        model=model_name,
        tokens_in=gen_response.tokens_in,
        tokens_out=gen_response.tokens_out,
    )
    baseline_usd = cost_tracker.calculate_baseline_cost(
        tokens_in=gen_response.tokens_in,
        tokens_out=gen_response.tokens_out,
        complex_model=complex_model,
    )
    savings_usd = round(max(0.0, baseline_usd - cost_usd), 8)

    cost_meta = CostMetadata(
        model_used=model_name,
        tokens_in=gen_response.tokens_in,
        tokens_out=gen_response.tokens_out,
        estimated_cost_usd=cost_usd,
        baseline_cost_usd=baseline_usd,
        savings_usd=savings_usd,
        cache_hit=False,
        latency_ms=0.0,
        query_tier=tier,
        tenant_id=state["tenant_id"],
        corpus_version=state["corpus_version"],
        retrieval_mode=state["retrieval_mode"],
    )

    return {**state, "answer": gen_response.answer, "cost_metadata": cost_meta}


def build_graph(retriever: HybridRetriever) -> Any:
    """Compile the cost-aware hybrid RAG StateGraph once at startup."""

    async def _retrieve(state: RAGState) -> RAGState:
        intent = state["complexity"].intent if state["complexity"] else "factual"
        chunks = await retriever.retrieve(
            query=state["query"],
            embedding=state["query_embedding"],
            top_k=state["top_k"],
            tenant_id=state["tenant_id"],
            corpus_version=state["corpus_version"],
            retrieval_mode=state["retrieval_mode"],
            intent=intent,
        )
        return {**state, "retrieved_chunks": chunks}

    graph: StateGraph = StateGraph(RAGState)
    graph.add_node("classify", classify_node)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("generate", generate_node)
    graph.add_node("shortcircuit", shortcircuit_node)

    graph.set_entry_point("classify")
    graph.add_edge("classify", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        _route_after_retrieve,
        {"generate": "generate", "shortcircuit": "shortcircuit"},
    )
    graph.add_edge("generate", END)
    graph.add_edge("shortcircuit", END)

    return graph.compile()
