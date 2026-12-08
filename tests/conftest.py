import os

# Configure safe deterministic defaults before any app module is imported.
os.environ.setdefault("POSTGRES_DSN", "postgresql://kushagraagarwal@localhost:5432/retrieve_rag_test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")
os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("EMBEDDING_PROVIDER", "hash")
os.environ.setdefault("RERANKER_MODE", "dynamic")
os.environ.setdefault("SIMPLE_MODEL", "gemini-2.5-flash")
os.environ.setdefault("COMPLEX_MODEL", "gemini-2.5-pro")
os.environ.setdefault("COMPLEXITY_THRESHOLD", "0.42")
os.environ.setdefault("CACHE_TTL", "3600")
os.environ.setdefault("CACHE_SIMILARITY_THRESHOLD", "0.92")
os.environ.setdefault("LOG_LEVEL", "WARNING")
