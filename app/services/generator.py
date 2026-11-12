from __future__ import annotations

import asyncio
import re

import httpx
import tiktoken
from google import genai
from google.genai import types

from app.config import cfg
from app.models.schemas import GeneratorResponse, RetrievedChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a precise technical assistant. Answer ONLY using the provided context chunks.\n"
    "Rules:\n"
    "1. Every factual statement MUST include an inline bracket citation like [chunk_0] or [chunk_1].\n"
    "2. Example: 'The default asyncpg connection pool size is 50 connections [chunk_0].'\n"
    "3. Preserve exact version numbers, error codes, CLI flags, and configuration values.\n"
    "4. If the context does not contain the answer, reply with exactly:\n"
    "I could not find relevant information in the provided documents."
)
_INSUFFICIENT = "I could not find relevant information in the provided documents."
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_ENC = tiktoken.get_encoding("cl100k_base")


def _build_context(chunks: list[RetrievedChunk]) -> str:
    lines: list[str] = []
    for idx, chunk in enumerate(chunks):
        header = f"{chunk.source_file} | {chunk.corpus_version} | {chunk.section_title}".strip(" |")
        lines.append(f"[chunk_{idx}] ({header})\n{chunk.text}")
    return "\n\n".join(lines)


def _extract_cited_ids(answer: str, chunk_count: int) -> list[str]:
    return [f"chunk_{i}" for i in range(chunk_count) if f"[chunk_{i}]" in answer]


def _resolve_provider(provider_override: str | None = None) -> str:
    requested = provider_override or cfg.LLM_PROVIDER
    if requested == "auto":
        return "gemini" if cfg.GEMINI_API_KEY else "ollama"
    return requested


def resolve_model_name(tier: str, provider_override: str | None = None) -> str:
    """Resolve concrete model identifier for the given complexity tier and active provider."""
    provider = _resolve_provider(provider_override)
    if provider == "gemini":
        return cfg.COMPLEX_MODEL if tier == "complex" else cfg.SIMPLE_MODEL
    if provider == "ollama":
        return cfg.OLLAMA_COMPLEX_MODEL if tier == "complex" else cfg.OLLAMA_SIMPLE_MODEL
    return "mock-complex" if tier == "complex" else "mock-simple"


def _call_gemini(model_name: str, prompt: str) -> types.GenerateContentResponse:
    client = genai.Client(api_key=cfg.GEMINI_API_KEY)
    return client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )


async def _call_ollama(model_name: str, prompt: str) -> tuple[str, int, int]:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.1, "num_predict": cfg.OLLAMA_MAX_TOKENS},
    }
    async with httpx.AsyncClient(timeout=cfg.OLLAMA_TIMEOUT_SECONDS) as client:
        resp = await client.post(f"{cfg.OLLAMA_BASE_URL}/api/chat", json=payload)
        resp.raise_for_status()
        body = resp.json()

    raw_text = (body.get("message") or {}).get("content", "")
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    tokens_in = int(body.get("prompt_eval_count") or len(_ENC.encode(prompt)))
    tokens_out = int(body.get("eval_count") or len(_ENC.encode(cleaned)))
    return cleaned, tokens_in, tokens_out


def _call_mock(query: str, chunks: list[RetrievedChunk]) -> tuple[str, int, int]:
    top = chunks[0]
    snippet = " ".join(top.text.splitlines()[:3]).strip()[:260]
    answer = f"Based on [chunk_0] ({top.source_file}, {top.corpus_version}): {snippet}"
    tokens_in = len(_ENC.encode(query)) + sum(len(_ENC.encode(c.text)) for c in chunks)
    tokens_out = len(_ENC.encode(answer))
    return answer, tokens_in, tokens_out


async def generate(
    query: str,
    chunks: list[RetrievedChunk],
    model_name: str,
    *,
    provider_override: str | None = None,
) -> GeneratorResponse:
    """Generate a grounded answer from retrieved chunks with citation tracking."""
    if not chunks:
        return GeneratorResponse(
            answer=_INSUFFICIENT,
            cited_chunk_ids=[],
            tokens_in=0,
            tokens_out=0,
        )

    context = _build_context(chunks)
    prompt = f"{context}\n\nQuestion: {query}\nAnswer (cite [chunk_N]):"
    provider = _resolve_provider(provider_override)

    if provider == "gemini":
        resp = await asyncio.to_thread(_call_gemini, model_name, prompt)
        answer = (resp.text or "").strip()
        usage = resp.usage_metadata
        tokens_in = int((usage.prompt_token_count or 0) if usage else 0)
        tokens_out = int((usage.candidates_token_count or 0) if usage else 0)
    elif provider == "ollama":
        answer, tokens_in, tokens_out = await _call_ollama(model_name, prompt)
    elif provider == "mock":
        answer, tokens_in, tokens_out = _call_mock(query, chunks)
    else:
        raise ValueError(f"unsupported LLM provider: {provider}")

    cited = _extract_cited_ids(answer, len(chunks))
    logger.info(
        "generation complete",
        extra={
            "provider": provider,
            "model": model_name,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cited_count": len(cited),
        },
    )
    return GeneratorResponse(
        answer=answer,
        cited_chunk_ids=cited,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )
