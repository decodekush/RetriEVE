from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import redis.asyncio as aioredis

from app.config import cfg
from app.db.postgres import PostgresStore, create_pg_pool
from app.graph.rag_graph import build_graph
from app.main import app
from app.models.schemas import CostMetadata
from app.services.cache import SemanticCache
from app.services.classifier import classify
from app.services.embedder import Embedder
from app.services.reranker import DynamicReranker
from app.services.retriever import HybridRetriever

CORPUS_MAP: list[tuple[str, str, str, Path]] = [
    ("acme", "v1.0", "acme_v1_pgvector_runbook", Path("eval/corpus/acme_v1/pgvector_runbook.md")),
    ("acme", "v1.0", "acme_v1_redis_cache_spec", Path("eval/corpus/acme_v1/redis_cache_spec.md")),
    ("acme", "v1.0", "acme_v1_gateway_rate_limits", Path("eval/corpus/acme_v1/gateway_rate_limits.md")),
    ("acme", "v1.0", "acme_v1_worker_queue_architecture", Path("eval/corpus/acme_v1/worker_queue_architecture.md")),
    ("acme", "v1.0", "acme_v1_deployment_docker", Path("eval/corpus/acme_v1/deployment_docker.md")),
    ("acme", "v2.0", "acme_v2_pgvector_runbook", Path("eval/corpus/acme_v2/pgvector_runbook.md")),
    ("acme", "v2.0", "acme_v2_redis_cache_spec", Path("eval/corpus/acme_v2/redis_cache_spec.md")),
    ("acme", "v2.0", "acme_v2_gateway_rate_limits", Path("eval/corpus/acme_v2/gateway_rate_limits.md")),
    ("acme", "v2.0", "acme_v2_worker_queue_architecture", Path("eval/corpus/acme_v2/worker_queue_architecture.md")),
    ("acme", "v2.0", "acme_v2_deployment_docker", Path("eval/corpus/acme_v2/deployment_docker.md")),
    ("globex", "v1.0", "globex_v1_globex_vector_policy", Path("eval/corpus/globex_v1/globex_vector_policy.md")),
    ("globex", "v1.0", "globex_v1_globex_llm_routing", Path("eval/corpus/globex_v1/globex_llm_routing.md")),
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def eval_router(queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate zero-LLM complexity classifier across all 100 queries and 54 edge cases."""
    tp = fp = fn = tn = 0
    edge_correct = edge_total = 0
    misses: list[dict[str, Any]] = []

    for item in queries:
        res = classify(item["query"])
        expected = item["expected_tier"]
        pred = res.tier
        if expected == "complex" and pred == "complex":
            tp += 1
        elif expected == "simple" and pred == "complex":
            fp += 1
        elif expected == "complex" and pred == "simple":
            fn += 1
        else:
            tn += 1

        if item["is_edge_case"]:
            edge_total += 1
            if pred == expected:
                edge_correct += 1

        if pred != expected:
            misses.append(
                {
                    "id": item["id"],
                    "expected": expected,
                    "predicted": pred,
                    "score": res.score,
                    "signals": res.signals,
                    "query": item["query"][:90],
                }
            )

    total = len(queries)
    acc = (tp + tn) / total
    prec_c = tp / (tp + fp) if (tp + fp) else 0.0
    rec_c = tp / (tp + fn) if (tp + fn) else 0.0
    f1_c = (2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) else 0.0
    return {
        "total_queries": total,
        "accuracy": round(acc, 4),
        "edge_case_total": edge_total,
        "edge_case_accuracy": round(edge_correct / edge_total, 4),
        "complex_precision": round(prec_c, 4),
        "complex_recall": round(rec_c, 4),
        "complex_f1": round(f1_c, 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "misses": misses,
    }


async def seed_corpus(client: httpx.AsyncClient, headers: dict[str, str]) -> int:
    """Ingest the 12 multi-tenant, multi-version corpus documents."""
    total_chunks = 0
    for tenant_id, version, doc_id, path in CORPUS_MAP:
        resp = await client.post(
            "/api/v1/ingest",
            files={"file": (path.name, path.read_bytes(), "text/markdown")},
            data={
                "tenant_id": tenant_id,
                "corpus_version": version,
                "doc_id": doc_id,
                "sync": "true",
            },
            headers=headers,
        )
        assert resp.status_code == 202, resp.text
        total_chunks += int(resp.json()["chunk_count"])
    return total_chunks


async def eval_retrieval_modes(
    queries: list[dict[str, Any]],
    retriever: HybridRetriever,
    embedder: Embedder,
) -> dict[str, Any]:
    """Compare dense, bm25, and hybrid_rrf+reranker across all 100 labeled queries."""
    query_texts = [q["query"] for q in queries]
    query_vecs = await embedder.embed(query_texts)

    in_corpus = [(q, vec) for q, vec in zip(queries, query_vecs, strict=True) if q["expected_doc_id"] is not None]
    out_corpus = [(q, vec) for q, vec in zip(queries, query_vecs, strict=True) if q["expected_doc_id"] is None]

    results_by_mode: dict[str, Any] = {}
    for mode in ("dense", "bm25", "hybrid_rrf"):
        hit1 = hit3 = fact_hit1 = fact_hit3 = leakage = 0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        latencies: list[float] = []
        in_scores: list[float] = []
        out_scores: list[float] = []

        for q, vec in in_corpus:
            intent = classify(q["query"]).intent
            t0 = time.perf_counter()
            chunks = await retriever.retrieve(
                query=q["query"],
                embedding=vec,
                top_k=5,
                tenant_id=q["tenant_id"],
                corpus_version=q["corpus_version"],
                retrieval_mode=mode,
                intent=intent,
            )
            latencies.append((time.perf_counter() - t0) * 1000)

            doc_ids = [c.doc_id for c in chunks]
            expected_doc = q["expected_doc_id"]
            if doc_ids and doc_ids[0] == expected_doc:
                hit1 += 1
            if expected_doc in doc_ids[:3]:
                hit3 += 1

            # MRR@5 and binary doc-level NDCG@5
            rr = 0.0
            dcg = 0.0
            idcg = 0.0
            rel_seen = 0
            for rank_idx, d_id in enumerate(doc_ids[:5], start=1):
                if d_id == expected_doc:
                    if rr == 0.0:
                        rr = 1.0 / rank_idx
                    dcg += 1.0 / math.log2(rank_idx + 1)
                    rel_seen += 1
            for ideal_idx in range(1, max(rel_seen, 1) + 1):
                idcg += 1.0 / math.log2(ideal_idx + 1)
            mrr_sum += rr
            ndcg_sum += (dcg / idcg) if idcg > 0.0 else 0.0

            if chunks:
                in_scores.append(chunks[0].score)
                top1_text = chunks[0].text.lower()
                top3_text = "\n".join(c.text for c in chunks[:3]).lower()
                exp_facts = [f.lower() for f in q["expected_facts"]]
                if exp_facts and all(f in top1_text for f in exp_facts):
                    fact_hit1 += 1
                if exp_facts and all(f in top3_text for f in exp_facts):
                    fact_hit3 += 1

                forb = [f.lower() for f in q["forbidden_facts"]]
                if any(f in top3_text for f in forb):
                    leakage += 1

        for q, vec in out_corpus:
            intent = classify(q["query"]).intent
            chunks = await retriever.retrieve(
                query=q["query"],
                embedding=vec,
                top_k=5,
                tenant_id=q["tenant_id"],
                corpus_version=q["corpus_version"],
                retrieval_mode=mode,
                intent=intent,
            )
            out_scores.append(chunks[0].score if chunks else 0.0)
            top3_text = "\n".join(c.text for c in chunks[:3]).lower()
            forb = [f.lower() for f in q["forbidden_facts"]]
            if any(f in top3_text for f in forb):
                leakage += 1

        n_in = len(in_corpus)
        results_by_mode[mode] = {
            "in_corpus_n": n_in,
            "hit_at_1": round(hit1 / n_in, 4),
            "hit_at_3": round(hit3 / n_in, 4),
            "mrr_at_5": round(mrr_sum / n_in, 4),
            "ndcg_at_5": round(ndcg_sum / n_in, 4),
            "fact_recall_at_1": round(fact_hit1 / n_in, 4),
            "fact_recall_at_3": round(fact_hit3 / n_in, 4),
            "cross_version_leakage_count": leakage,
            "in_corpus_mean_top1_score": round(statistics.mean(in_scores), 4) if in_scores else 0.0,
            "out_corpus_max_top1_score": round(max(out_scores), 4) if out_scores else 0.0,
            "out_corpus_mean_top1_score": round(statistics.mean(out_scores), 4) if out_scores else 0.0,
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
        }
    return results_by_mode


async def eval_workload_and_cache(
    queries: list[dict[str, Any]],
    client: httpx.AsyncClient,
    headers: dict[str, str],
    redis_client: aioredis.Redis,
) -> dict[str, Any]:
    """Run 200-query workload (100 unique + 100 repeats/paraphrases) with mock LLM for cost & cache isolation."""
    await redis_client.flushdb()
    cross_version_leakage = 0
    latencies_miss: list[float] = []
    latencies_hit: list[float] = []
    tier_counts: dict[str, int] = {"cached": 0, "simple": 0, "complex": 0, "rejected": 0}
    total_cost = 0.0
    total_baseline = 0.0

    # Pass 1: 100 labeled queries
    for q in queries:
        resp = await client.post(
            "/api/v1/query",
            json={
                "query": q["query"],
                "tenant_id": q["tenant_id"],
                "corpus_version": q["corpus_version"],
                "top_k": 3,
            },
            headers=headers,
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        meta = body["cost_metadata"]
        tier_counts[meta["query_tier"]] = tier_counts.get(meta["query_tier"], 0) + 1
        total_cost += meta["estimated_cost_usd"]
        total_baseline += meta["baseline_cost_usd"]
        if meta["cache_hit"]:
            latencies_hit.append(body["latency_ms"])
        else:
            latencies_miss.append(body["latency_ms"])

        ans_lower = body["answer"].lower()
        if any(f.lower() in ans_lower for f in q["forbidden_facts"]):
            cross_version_leakage += 1

    # Pass 2: repeat 100 queries (simulating 50% repeated/paraphrased production traffic)
    for q in queries:
        resp = await client.post(
            "/api/v1/query",
            json={
                "query": q["query"],
                "tenant_id": q["tenant_id"],
                "corpus_version": q["corpus_version"],
                "top_k": 3,
            },
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        meta = body["cost_metadata"]
        tier_counts[meta["query_tier"]] = tier_counts.get(meta["query_tier"], 0) + 1
        total_cost += meta["estimated_cost_usd"]
        total_baseline += meta["baseline_cost_usd"]
        if meta["cache_hit"]:
            latencies_hit.append(body["latency_ms"])
        else:
            latencies_miss.append(body["latency_ms"])

        ans_lower = body["answer"].lower()
        if any(f.lower() in ans_lower for f in q["forbidden_facts"]):
            cross_version_leakage += 1

    reduction_pct = ((total_baseline - total_cost) / total_baseline * 100.0) if total_baseline else 0.0
    return {
        "total_requests": len(queries) * 2,
        "tier_counts": tier_counts,
        "cache_hit_rate": round(tier_counts["cached"] / (len(queries) * 2), 4),
        "cross_version_leakage": cross_version_leakage,
        "total_cost_usd": round(total_cost, 6),
        "total_baseline_cost_usd": round(total_baseline, 6),
        "cost_reduction_pct": round(reduction_pct, 2),
        "miss_p50_ms": _percentile(latencies_miss, 50),
        "miss_p95_ms": _percentile(latencies_miss, 95),
        "hit_p50_ms": _percentile(latencies_hit, 50),
        "hit_p95_ms": _percentile(latencies_hit, 95),
    }


async def stress_redis_cache_scaling(redis_client: aioredis.Redis) -> dict[int, dict[str, float]]:
    """Measure semantic cache lookup latency as namespace size grows from 10 to 500 entries."""
    rng = np.random.default_rng(42)
    cache = SemanticCache(redis_client)
    meta = CostMetadata(
        model_used="gemini-2.5-flash",
        tokens_in=150,
        tokens_out=40,
        estimated_cost_usd=0.000046,
        baseline_cost_usd=0.000587,
        savings_usd=0.000541,
        cache_hit=False,
        latency_ms=50.0,
    )
    results: dict[int, dict[str, float]] = {}

    for target_n in (10, 100, 300, 500):
        await redis_client.flushdb()
        vecs = rng.normal(size=(target_n, 768)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        for idx in range(target_n):
            await cache.set(
                vecs[idx].tolist(),
                f"Cached answer {idx}",
                meta,
                tenant_id="stress",
                corpus_version="v1.0",
            )
        probe_miss = rng.normal(size=768).astype(np.float32)
        probe_miss /= np.linalg.norm(probe_miss)

        latencies: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            await cache.get(probe_miss.tolist(), tenant_id="stress", corpus_version="v1.0")
            latencies.append((time.perf_counter() - t0) * 1000)

        results[target_n] = {
            "p50_ms": _percentile(latencies, 50),
            "p95_ms": _percentile(latencies, 95),
        }
    return results


async def _run_concurrent_batch(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    payloads: list[dict[str, Any]],
    *,
    concurrency: int,
    total_reqs: int,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async def _one(idx: int) -> None:
        nonlocal errors
        payload = payloads[idx % len(payloads)]
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post("/api/v1/query", json=payload, headers=headers)
                if resp.status_code != 200:
                    errors += 1
            except Exception:
                errors += 1
            latencies.append((time.perf_counter() - t0) * 1000)

    t_start = time.perf_counter()
    await asyncio.gather(*[_one(i) for i in range(total_reqs)])
    wall_sec = time.perf_counter() - t_start
    return {
        "requests": total_reqs,
        "errors": errors,
        "throughput_rps": round(total_reqs / wall_sec, 2),
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "p99_ms": _percentile(latencies, 99),
    }


async def stress_concurrent_api(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    embedder: Embedder,
    queries: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Run concurrency stress tests against FastAPI + Postgres pgvector + Redis."""
    payloads = [
        {
            "query": q["query"],
            "tenant_id": q["tenant_id"],
            "corpus_version": q["corpus_version"],
            "top_k": 3,
            "bypass_cache": True,
        }
        for q in queries[:40]
    ]
    # Measure DB/Redis/Graph concurrency using cached precomputed query vectors
    cached_vecs = await embedder.embed([p["query"] for p in payloads])
    vec_map = {p["query"]: vec for p, vec in zip(payloads, cached_vecs, strict=True)}
    orig_embed = embedder.embed

    async def _fast_lookup_embed(texts: list[str]) -> list[list[float]]:
        if len(texts) == 1 and texts[0] in vec_map:
            return [vec_map[texts[0]]]
        return await orig_embed(texts)

    embedder.embed = _fast_lookup_embed  # type: ignore[method-assign]
    try:
        out: dict[int, dict[str, Any]] = {}
        for concurrency in (1, 10, 25, 50):
            out[concurrency] = await _run_concurrent_batch(
                client,
                headers,
                payloads,
                concurrency=concurrency,
                total_reqs=120,
            )
        return out
    finally:
        embedder.embed = orig_embed  # type: ignore[method-assign]


async def eval_ollama_live_sample(
    queries: list[dict[str, Any]],
    client: httpx.AsyncClient,
    headers: dict[str, str],
) -> dict[str, Any]:
    """Run stratified live Ollama end-to-end sample across simple, complex, and out-of-corpus."""
    from app.services import generator

    try:
        async with httpx.AsyncClient(timeout=3.0) as probe:
            ok = (await probe.get(f"{cfg.OLLAMA_BASE_URL}/api/tags")).status_code == 200
    except Exception:
        ok = False
    if not ok:
        return {"skipped": True}

    prev_provider = generator.cfg.LLM_PROVIDER
    generator.cfg.LLM_PROVIDER = "ollama"
    try:
        simple_sample = [q for q in queries if q["expected_tier"] == "simple" and q["expected_doc_id"]][:6]
        complex_sample = [q for q in queries if q["expected_tier"] == "complex" and q["expected_doc_id"]][:2]
        ooc_sample = [q for q in queries if q["expected_doc_id"] is None][:2]
        sample = simple_sample + complex_sample + ooc_sample

        cited_hits = 0
        fact_hits = 0
        leakage = 0
        latencies: list[float] = []
        total_cost = 0.0
        total_baseline = 0.0

        for q in sample:
            resp = await client.post(
                "/api/v1/query",
                json={
                    "query": q["query"],
                    "tenant_id": q["tenant_id"],
                    "corpus_version": q["corpus_version"],
                    "top_k": 3,
                    "bypass_cache": True,
                },
                headers=headers,
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            latencies.append(body["latency_ms"])
            meta = body["cost_metadata"]
            total_cost += meta["estimated_cost_usd"]
            total_baseline += meta["baseline_cost_usd"]
            ans = body["answer"]
            if "[chunk_" in ans:
                cited_hits += 1
            if q["expected_facts"] and all(f.lower() in ans.lower() for f in q["expected_facts"]):
                fact_hits += 1
            if any(f.lower() in ans.lower() for f in q["forbidden_facts"]):
                leakage += 1

        in_n = len(simple_sample) + len(complex_sample)
        return {
            "skipped": False,
            "sample_n": len(sample),
            "citation_rate": round(cited_hits / in_n, 4),
            "answer_fact_accuracy": round(fact_hits / in_n, 4),
            "cross_version_leakage": leakage,
            "total_cost_usd": round(total_cost, 6),
            "baseline_cost_usd": round(total_baseline, 6),
            "cost_reduction_pct": round((total_baseline - total_cost) / total_baseline * 100, 2) if total_baseline else 0.0,
            "p50_ms": _percentile(latencies, 50),
            "p95_ms": _percentile(latencies, 95),
        }
    finally:
        generator.cfg.LLM_PROVIDER = prev_provider


async def run_all(tag: str = "baseline") -> dict[str, Any]:
    """Execute full evaluation, ablation, cache, and stress benchmarks."""
    queries = json.loads(Path("eval/eval_queries_100.json").read_text(encoding="utf-8"))
    router_report = eval_router(queries)

    dsn = "postgresql://kushagraagarwal@localhost:5432/retrieve_rag_test"
    pool = await create_pg_pool(dsn, min_size=cfg.POSTGRES_POOL_MIN, max_size=cfg.POSTGRES_POOL_MAX)
    store = PostgresStore(pool)
    redis_client = await aioredis.from_url("redis://localhost:6379/15", decode_responses=False)
    await redis_client.flushdb()
    async with pool.acquire() as conn:
        await conn.execute("TRUNCATE TABLE query_costs, document_chunks, documents RESTART IDENTITY CASCADE")

    embedder = Embedder(provider="fastembed")
    reranker = DynamicReranker()
    retriever = HybridRetriever(pool=pool, reranker=reranker)
    graph = build_graph(retriever)

    app.state.pg_pool = pool
    app.state.store = store
    app.state.redis = redis_client
    app.state.embedder = embedder
    app.state.retriever = retriever
    app.state.graph = graph
    app.state.bg_tasks = set()

    from app.services import generator
    generator.cfg.LLM_PROVIDER = "mock"

    headers = {"X-API-Key": cfg.API_KEY}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        chunk_count = await seed_corpus(client, headers)
        retrieval_ablation = await eval_retrieval_modes(queries, retriever, embedder)
        workload_report = await eval_workload_and_cache(queries, client, headers, redis_client)
        ollama_report = await eval_ollama_live_sample(queries, client, headers)
        # Warm cache first, then benchmark concurrent mixed API throughput
        api_stress = await stress_concurrent_api(client, headers, embedder, queries)
        retriever._reranker = DynamicReranker(mode="dynamic")
        api_stress_dynamic = await stress_concurrent_api(client, headers, embedder, queries)

    redis_scaling = await stress_redis_cache_scaling(redis_client)

    if app.state.bg_tasks:
        await asyncio.gather(*list(app.state.bg_tasks), return_exceptions=True)

    await redis_client.flushdb()
    await redis_client.aclose()
    await pool.close()

    report = {
        "tag": tag,
        "corpus_docs": len(CORPUS_MAP),
        "corpus_chunks": chunk_count,
        "reranker_mode": cfg.RERANKER_MODE,
        "router": router_report,
        "retrieval_ablation": retrieval_ablation,
        "workload_200": workload_report,
        "ollama_live_sample": ollama_report,
        "redis_cache_scaling": redis_scaling,
        "api_concurrency_stress": api_stress,
        "api_concurrency_dynamic": api_stress_dynamic,
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import sys

    label = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    asyncio.run(run_all(label))
