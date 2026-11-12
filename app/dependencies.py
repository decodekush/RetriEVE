from __future__ import annotations

from fastapi import Header, HTTPException, Request

from app.config import cfg
from app.db.postgres import PostgresStore
from app.services.embedder import Embedder
from app.services.retriever import HybridRetriever


def get_store(request: Request) -> PostgresStore:
    """Return the PostgreSQL store bound to app state at startup."""
    return request.app.state.store


def get_retriever(request: Request) -> HybridRetriever:
    """Return the HybridRetriever bound to app state at startup."""
    return request.app.state.retriever


def get_redis(request: Request):
    """Return the redis.asyncio client bound to app state at startup."""
    return request.app.state.redis


def get_embedder(request: Request) -> Embedder:
    """Return the Embedder singleton bound to app state at startup."""
    return request.app.state.embedder


def get_graph(request: Request):
    """Return the compiled RAG LangGraph bound to app state at startup."""
    return request.app.state.graph


async def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Reject missing or invalid X-API-Key headers with HTTP 401."""
    if not x_api_key or x_api_key != cfg.API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing API key")
