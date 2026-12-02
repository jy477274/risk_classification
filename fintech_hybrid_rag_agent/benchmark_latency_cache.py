import os
import time
from functools import lru_cache
import numpy as np
import pandas as pd

from hybrid_retriever import HybridPolicyRetriever, PolicyChunk, load_and_chunk_policies

class CachedHybridPolicyRetriever(HybridPolicyRetriever):
    #Extends HybridPolicyRetriever with LRU query-embedding caching and full-result caching

    def __init__(self, chunks: list[PolicyChunk], cache_maxsize: int = 256) -> None:
        super().__init__(chunks)
        self.cache_maxsize = cache_maxsize

        #Bind instance-level LRU caches cleanly without leaking self across instances
        self._cached_encode_query = lru_cache(maxsize=cache_maxsize)(self._encode_query_uncached)
        self._cached_rerank = lru_cache(maxsize=cache_maxsize)(self._search_reranked_uncached)

    def _encode_query_uncached(self, query: str) -> bytes:
        bge_query = f"Represent this sentence for searching relevant passages: {query}"
        q_emb = self.embed_model.encode([bge_query], normalize_embeddings=True)
        return np.asarray(q_emb, dtype=np.float32).tobytes()

    def _search_reranked_uncached(self, query: str, recall_k: int, final_top_k: int, score_threshold: float,
                                  min_fallback_threshold: float,) -> tuple[tuple[PolicyChunk, float], ...]:
        results = super().search_reranked(
            query=query,
            recall_k=recall_k,
            final_top_k=final_top_k,
            score_threshold=score_threshold,
            min_fallback_threshold=min_fallback_threshold
        )
        return tuple(results)

    def search_dense(self, query: str, top_k: int = 5) -> list[tuple[PolicyChunk, float]]:
        emb_bytes = self._cached_encode_query(query)
        q_emb = np.frombuffer(emb_bytes, dtype=np.float32).reshape(1, -1)
        scores, indices = self.faiss_index.search(q_emb, top_k)
        return [(self.chunks[idx], float(score)) for idx, score in zip(indices[0], scores[0])]

    def search_reranked(self, query: str, recall_k: int = 10, final_top_k: int = 3, score_threshold: float = -6.5,
                        min_fallback_threshold: float = -7.2) -> list[tuple[PolicyChunk, float]]:
        return list(self._cached_rerank(query, recall_k, final_top_k, score_threshold, min_fallback_threshold))

    def cache_stats(self) -> dict:
        return {
            "embedding_cache": self._cached_encode_query.cache_info()._asdict(),
            "rerank_result_cache": self._cached_rerank.cache_info()._asdict(),
        }

def percentile_ms(samples_ms: list[float], p: float) -> float:
    return float(np.percentile(samples_ms, p))

def main() -> None:
    policies_path = "fintech_hybrid_rag_agent/policies"
    chunks = load_and_chunk_policies(policies_path)
    retriever = CachedHybridPolicyRetriever(chunks, cache_maxsize=256)

    sample_queries = [
        "What are the restrictions for MCC 6051 and when is POL-ATO-204 cooldown shortened?",
        "A user turned off two-factor authentication from a brand-new phone and wants to cash out immediately.",
        "A 30-day-old Tier-1 account had an ACH deposit bounce for insufficient funds after buying crypto within 15 minutes.",
        "User connected from an Iranian IP via VPN and tried to withdraw $4,500 in USDT to an external address.",
        "What happens when an ACH pull returns with code R10 versus R01?",
    ]

    #Cold-Cache stage breakdown (1 pass per query)
    dense_cold, bm25_cold, rrf_cold, rerank_cold = [], [], [], []
    for q in sample_queries:
        t0 = time.perf_counter()
        retriever.search_dense(q, top_k=10)
        dense_cold.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        retriever.search_bm25(q, top_k=10)
        bm25_cold.append((time.perf_counter() - t0) * 1000)

        #clear caches before full cold end-to-end rerank measurement
        retriever._cached_encode_query.cache_clear()
        retriever._cached_rerank.cache_clear()

        t0 = time.perf_counter()
        retriever.search_reranked(q, recall_k=10, final_top_k=3)
        rerank_cold.append((time.perf_counter() - t0) * 1000)

    #Warm-Cache workload (50 simulated agent lookups with 80% repeat / 20% cold queries)
    workload = (sample_queries * 8) + [
        f"Check AML velocity rule for transaction batch #{i} over $10,000" for i in range(10)
    ]
    warm_latencies = []
    for q in workload:
        t0 = time.perf_counter()
        retriever.search_reranked(q, recall_k=10, final_top_k=3)
        warm_latencies.append((time.perf_counter() - t0) * 1000)

    report = pd.DataFrame(
        [
            {
                "Stage / Workload": "Stage 1a: Dense FAISS (Cold)",
                "Mean (ms)": round(np.mean(dense_cold), 2),
                "P50 (ms)": round(percentile_ms(dense_cold, 50), 2),
                "P95 (ms)": round(percentile_ms(dense_cold, 95), 2),
            },
            {
                "Stage / Workload": "Stage 1b: Sparse BM25",
                "Mean (ms)": round(np.mean(bm25_cold), 2),
                "P50 (ms)": round(percentile_ms(bm25_cold, 50), 2),
                "P95 (ms)": round(percentile_ms(bm25_cold, 95), 2),
            },
            {
                "Stage / Workload": "Stage 1+2: Hybrid + Rerank (Cold)",
                "Mean (ms)": round(np.mean(rerank_cold), 2),
                "P50 (ms)": round(percentile_ms(rerank_cold, 50), 2),
                "P95 (ms)": round(percentile_ms(rerank_cold, 95), 2),
            },
            {
                "Stage / Workload": "Stage 1+2: Cached Workload (80% Hit)",
                "Mean (ms)": round(np.mean(warm_latencies), 2),
                "P50 (ms)": round(percentile_ms(warm_latencies, 50), 2),
                "P95 (ms)": round(percentile_ms(warm_latencies, 95), 2),
            },
        ]
    )

    print("\n=== LATENCY PROFILING & LRU CACHE BENCHMARK ===\n")
    print(report.to_string(index=False))
    print("\nCache Hit/Miss Telemetry:", retriever.cache_stats())


if __name__ == "__main__":
    main()