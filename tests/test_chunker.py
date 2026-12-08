import pytest

from app.services.chunker import chunk, extract_text


def test_chunk_preserves_markdown_headings_and_code_blocks():
    doc = (
        "# Service Guide\n\n"
        "## Connection Pool\n\n"
        "Pool size is 50.\n\n"
        "```sql\n"
        "CREATE INDEX idx_emb ON chunks USING hnsw (embedding vector_cosine_ops);\n"
        "SELECT COUNT(*) FROM chunks;\n"
        "```\n\n"
        "## Retry Policy\n\n"
        "Use exponential backoff up to 3 attempts."
    )
    chunks = chunk(doc, "doc-1", tenant_id="acme", corpus_version="v2.0")
    assert len(chunks) == 2
    assert chunks[0].section_title == "Connection Pool"
    assert chunks[0].heading_path == "Service Guide > Connection Pool"
    assert "```sql" in chunks[0].text and "SELECT COUNT(*)" in chunks[0].text
    assert chunks[1].section_title == "Retry Policy"
    assert chunks[1].tenant_id == "acme"
    assert chunks[1].corpus_version == "v2.0"


def test_chunk_empty_returns_empty_list():
    assert chunk("   \n\n  ", "doc-empty") == []


def test_chunk_windows_oversized_block():
    big = " ".join(f"tok{i}" for i in range(600))
    chunks = chunk(big, "doc-big", max_tokens=120, overlap_tokens=20)
    assert len(chunks) >= 5
    assert all(c.token_count <= 125 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_extract_text_utf8_and_error_cases():
    assert extract_text(b"# Heading\nbody", "note.md") == "# Heading\nbody"
    with pytest.raises(ValueError, match="UTF-8"):
        extract_text(b"\xff\xfe\x00\x00", "bad.txt")
    with pytest.raises(ValueError):
        extract_text(b"not a pdf", "broken.pdf")
