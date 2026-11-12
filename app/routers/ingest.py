from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Form, HTTPException, UploadFile

from app.config import cfg
from app.db.postgres import PostgresStore
from app.dependencies import get_embedder, get_redis, get_store, verify_api_key
from app.models.schemas import IngestResponse
from app.services.cache import SemanticCache
from app.services.chunker import chunk, extract_text
from app.services.embedder import Embedder
from app.utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)

_ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}


async def _ingest_document(
    *,
    text: str,
    doc_id: str,
    tenant_id: str,
    corpus_version: str,
    source_file: str,
    content_hash: str,
    store: PostgresStore,
    embedder: Embedder,
    redis,
) -> int:
    chunks = chunk(
        text,
        doc_id,
        tenant_id=tenant_id,
        corpus_version=corpus_version,
    )
    if not chunks:
        return 0

    texts = [c.text for c in chunks]
    embeddings = await embedder.embed(texts)
    stored_count = await store.upsert_document(
        doc_id=doc_id,
        tenant_id=tenant_id,
        corpus_version=corpus_version,
        source_file=source_file,
        content_hash=content_hash,
        chunks=chunks,
        embeddings=embeddings,
        metadata={"source_file": source_file},
    )

    if redis is not None:
        try:
            cache = SemanticCache(redis)
            await cache.invalidate(tenant_id=tenant_id, corpus_version=corpus_version)
        except Exception as exc:
            logger.warning(
                "failed to invalidate semantic cache on ingest",
                extra={"tenant_id": tenant_id, "corpus_version": corpus_version, "error": str(exc)},
            )

    logger.info(
        "ingest complete",
        extra={
            "doc_id": doc_id,
            "tenant_id": tenant_id,
            "corpus_version": corpus_version,
            "chunks": stored_count,
            "source_file": source_file,
        },
    )
    return stored_count


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=202,
    dependencies=[Depends(verify_api_key)],
)
async def ingest(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    tenant_id: str = Form(default=cfg.DEFAULT_TENANT_ID),
    corpus_version: str = Form(default=cfg.DEFAULT_CORPUS_VERSION),
    doc_id: str | None = Form(default=None),
    sync: bool = Form(default=False),
    store: PostgresStore = Depends(get_store),
    embedder: Embedder = Depends(get_embedder),
    redis=Depends(get_redis),
) -> IngestResponse:
    """Validate upload, chunk by structure, embed, persist to pgvector, and invalidate version cache."""
    source_file = file.filename or "unknown"
    suffix = Path(source_file).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported file type '{suffix}': allowed {sorted(_ALLOWED_EXTENSIONS)}",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="uploaded file is empty")

    try:
        text = extract_text(raw, source_file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    request_id = str(uuid.uuid4())
    resolved_doc_id = doc_id or str(uuid.uuid4())
    content_hash = hashlib.sha256(raw).hexdigest()

    if sync:
        chunk_count = await _ingest_document(
            text=text,
            doc_id=resolved_doc_id,
            tenant_id=tenant_id,
            corpus_version=corpus_version,
            source_file=source_file,
            content_hash=content_hash,
            store=store,
            embedder=embedder,
            redis=redis,
        )
        return IngestResponse(
            request_id=request_id,
            doc_id=resolved_doc_id,
            tenant_id=tenant_id,
            corpus_version=corpus_version,
            chunk_count=chunk_count,
            status="indexed",
        )

    background_tasks.add_task(
        _ingest_document,
        text=text,
        doc_id=resolved_doc_id,
        tenant_id=tenant_id,
        corpus_version=corpus_version,
        source_file=source_file,
        content_hash=content_hash,
        store=store,
        embedder=embedder,
        redis=redis,
    )
    logger.info(
        "ingest queued",
        extra={
            "request_id": request_id,
            "doc_id": resolved_doc_id,
            "tenant_id": tenant_id,
            "corpus_version": corpus_version,
            "source_file": source_file,
        },
    )
    return IngestResponse(
        request_id=request_id,
        doc_id=resolved_doc_id,
        tenant_id=tenant_id,
        corpus_version=corpus_version,
        chunk_count=0,
        status="processing",
    )
