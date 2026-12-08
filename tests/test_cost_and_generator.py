import pytest

from app.models.schemas import RetrievedChunk
from app.services.cost_tracker import calculate_baseline_cost, calculate_cost
from app.services.generator import _INSUFFICIENT, generate


def test_cost_calculation_and_savings_math():
    flash_cost = calculate_cost("gemini-2.5-flash", tokens_in=1000, tokens_out=200)
    pro_cost = calculate_baseline_cost(tokens_in=1000, tokens_out=200, complex_model="gemini-2.5-pro")
    assert flash_cost > 0.0
    assert pro_cost > flash_cost * 5
    assert calculate_cost("unknown-model", 100, 100) == 0.0


@pytest.mark.asyncio
async def test_generator_empty_chunks_short_circuits_without_llm():
    resp = await generate("what is pgvector?", [], "gemini-2.5-flash", provider_override="mock")
    assert resp.answer == _INSUFFICIENT
    assert resp.tokens_in == 0
    assert resp.tokens_out == 0
    assert resp.cited_chunk_ids == []


@pytest.mark.asyncio
async def test_generator_mock_cites_retrieved_chunk():
    chunks = [
        RetrievedChunk(
            doc_id="d1",
            chunk_index=0,
            score=0.85,
            text="Default pool size is 50 connections.",
            source_file="pgvector_runbook.md",
            corpus_version="v2.0",
            section_title="Pool",
        )
    ]
    resp = await generate("pool size?", chunks, "mock-simple", provider_override="mock")
    assert "[chunk_0]" in resp.answer
    assert resp.cited_chunk_ids == ["chunk_0"]
    assert resp.tokens_in > 0 and resp.tokens_out > 0
