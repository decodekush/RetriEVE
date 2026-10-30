from __future__ import annotations

import io
import re
from pathlib import Path

import tiktoken
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.models.schemas import Chunk

_ENCODING = tiktoken.get_encoding("cl100k_base")
_DEFAULT_CHUNK_SIZE = 384
_DEFAULT_OVERLAP = 48
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def extract_text(raw: bytes, source_file: str) -> str:
    """Extract UTF-8 text from Markdown, plain text, or PDF uploads."""
    suffix = Path(source_file).suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(raw))
            pages = [
                f"## Page {idx + 1}\n{(page.extract_text() or '').strip()}"
                for idx, page in enumerate(reader.pages)
                if (page.extract_text() or "").strip()
            ]
        except PyPdfError as exc:
            raise ValueError(f"invalid PDF file '{source_file}': {exc}") from exc
        if not pages:
            raise ValueError(f"PDF '{source_file}' contains no extractable text")
        return "\n\n".join(pages)

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"failed to decode file '{source_file}' as UTF-8: {exc}") from exc


def _split_atomic_blocks(section_body: str) -> list[str]:
    """Split text into paragraphs while keeping fenced code blocks intact."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in section_body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            current.append(line)
            if not in_fence:
                blocks.append("\n".join(current).strip())
                current = []
            continue

        if not in_fence and not stripped:
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            continue

        current.append(line)

    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def _extract_sections(text: str) -> list[tuple[str, str, str]]:
    """Parse markdown headings into (section_title, heading_path, body) tuples."""
    sections: list[tuple[str, str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = "Document"
    current_path = "Document"
    buf: list[str] = []
    in_fence = False

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            continue

        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            body = "\n".join(buf).strip()
            if body:
                sections.append((current_title, current_path, body))
                buf = []
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_title = title
            current_path = " > ".join(item[1] for item in heading_stack)
            continue

        buf.append(line)

    tail = "\n".join(buf).strip()
    if tail:
        sections.append((current_title, current_path, tail))
    return sections


def _window_tokens(text: str, max_tokens: int, overlap: int) -> list[tuple[str, int]]:
    """Split oversized single blocks into overlapping token windows."""
    tokens = _ENCODING.encode(text)
    if len(tokens) <= max_tokens:
        return [(text, len(tokens))]

    windows: list[tuple[str, int]] = []
    start = 0
    while start < len(tokens):
        end = start + max_tokens
        slice_tokens = tokens[start:end]
        windows.append((_ENCODING.decode(slice_tokens), len(slice_tokens)))
        next_start = end - overlap
        start = next_start if next_start > start else start + 1
    return windows


def chunk(
    text: str,
    doc_id: str,
    *,
    tenant_id: str = "default",
    corpus_version: str = "v1.0",
    max_tokens: int = _DEFAULT_CHUNK_SIZE,
    overlap_tokens: int = _DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Split engineering text into structure-aware, code-block-preserving chunks."""
    stripped = text.strip()
    if not stripped:
        return []

    sections = _extract_sections(stripped)
    chunks: list[Chunk] = []
    chunk_idx = 0

    for section_title, heading_path, body in sections:
        blocks = _split_atomic_blocks(body)
        if not blocks:
            continue

        header_prefix = f"[{heading_path}]\n" if heading_path != "Document" else ""
        acc_blocks: list[str] = []
        acc_tokens = 0

        for block in blocks:
            block_tokens = len(_ENCODING.encode(block))
            if block_tokens > max_tokens:
                if acc_blocks:
                    joined = header_prefix + "\n\n".join(acc_blocks)
                    chunks.append(
                        Chunk(
                            text=joined,
                            index=chunk_idx,
                            token_count=len(_ENCODING.encode(joined)),
                            doc_id=doc_id,
                            section_title=section_title,
                            heading_path=heading_path,
                            tenant_id=tenant_id,
                            corpus_version=corpus_version,
                        )
                    )
                    chunk_idx += 1
                    acc_blocks = []
                    acc_tokens = 0

                for win_text, _ in _window_tokens(block, max_tokens - 24, overlap_tokens):
                    full_text = header_prefix + win_text
                    chunks.append(
                        Chunk(
                            text=full_text,
                            index=chunk_idx,
                            token_count=len(_ENCODING.encode(full_text)),
                            doc_id=doc_id,
                            section_title=section_title,
                            heading_path=heading_path,
                            tenant_id=tenant_id,
                            corpus_version=corpus_version,
                        )
                    )
                    chunk_idx += 1
                continue

            if acc_blocks and acc_tokens + block_tokens > max_tokens:
                joined = header_prefix + "\n\n".join(acc_blocks)
                chunks.append(
                    Chunk(
                        text=joined,
                        index=chunk_idx,
                        token_count=len(_ENCODING.encode(joined)),
                        doc_id=doc_id,
                        section_title=section_title,
                        heading_path=heading_path,
                        tenant_id=tenant_id,
                        corpus_version=corpus_version,
                    )
                )
                chunk_idx += 1
                # carry trailing block as semantic overlap if it fits comfortably
                if len(_ENCODING.encode(acc_blocks[-1])) <= overlap_tokens * 2:
                    acc_blocks = [acc_blocks[-1], block]
                    acc_tokens = len(_ENCODING.encode("\n\n".join(acc_blocks)))
                else:
                    acc_blocks = [block]
                    acc_tokens = block_tokens
            else:
                acc_blocks.append(block)
                acc_tokens += block_tokens

        if acc_blocks:
            joined = header_prefix + "\n\n".join(acc_blocks)
            chunks.append(
                Chunk(
                    text=joined,
                    index=chunk_idx,
                    token_count=len(_ENCODING.encode(joined)),
                    doc_id=doc_id,
                    section_title=section_title,
                    heading_path=heading_path,
                    tenant_id=tenant_id,
                    corpus_version=corpus_version,
                )
            )
            chunk_idx += 1

    return chunks
