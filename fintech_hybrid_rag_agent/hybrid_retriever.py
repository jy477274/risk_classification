import re
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

@dataclass
class PolicyChunk:
    chunk_id: str
    source_file: str
    policy_code: str
    section_title: str
    text: str

def load_and_chunk_policies(policies_dir: str = "policies") -> list[PolicyChunk]:
    #structure-aware chunker splits on [POL-...] policy sections and retains parent doc context
    chunks: list[PolicyChunk] = []

    for md_file in sorted(Path(policies_dir).glob("*.md")):
        raw_text = md_file.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        doc_title = lines[0].lstrip("# ").strip() if lines else md_file.name

        #split at level 2 policy headings
        sections = re.split(r"(?=^## \[(POL-[A-Z]+-\d+\]))", raw_text, flags=re.MULTILINE)

        for sec in sections:
            sec = sec.strip()
            if not sec.startswith("## [POL-"):
                continue

            header_line = sec.splitlines()[0]
            match = re.match(r"^## \[(POL-[A-Z]+-\d+)\]\s*(.+)$", header_line)
            policy_code = match.group(1) if match else "UNKNOWN"
            section_title = match.group(2).strip() if match else header_line

            #prepend document domain so dense embeddings capture domain + rule context
            enriched_text = f"Document: {doc_title}\nPolicy: [{policy_code}] {section_title}\n\n{sec}"

            chunks.append(
                PolicyChunk(
                    chunk_id=policy_code,
                    source_file=md_file.name,
                    policy_code=policy_code,
                    section_title=section_title,
                    text=enriched_text,
                )
            )

    return chunks

def tokenize_for_bm25(text: str) -> list[str]:
    #preserves hyphenated policy codes alongside text
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())

class HybridPolicyRetriever:
    def __init__(
            self, chunks: list[PolicyChunk], 
            embed_model_name: str = "BAAI/bge-small-en-v1.5",
            rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", 
            ) -> None:
        self.chunks = chunks
        self.embed_model = SentenceTransformer(embed_model_name)
        self.reranker = CrossEncoder(rerank_model_name)

        #1. Sparse BM25 Index
        tokenized_corpus = [tokenize_for_bm25(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        #2. Dense FAISS Index (Inner product on L2-normalized embeddings = Cosine Similarity)
        corpus_text = [c.text for c in chunks]
        embeddings = self.embed_model.encode(corpus_text, normalize_embeddings=True)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)

        dim = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.embeddings)

    def search_dense(self, query: str, top_k: int = 5) -> list[tuple[PolicyChunk, float]]:
        #query instruction prefix
        bge_query = f"Represent this sentence for searching relevant passages: {query}"
        q_emb = self.embed_model.encode([bge_query], normalize_embeddings=True)
        scores, indices = self.faiss_index.search(np.asarray(q_emb, dtype=np.float32), top_k)
        return [(self.chunks[idx], float(score)) for idx, score in zip(indices[0], scores[0])]

    def search_bm25(self, query: str, top_k: int = 5) -> list[tuple[PolicyChunk, float]]:
        q_tokens = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[idx], float(scores[idx])) for idx in top_indices]

    def search_hybrid_rrf(self, query: str, top_k: int = 5, candidate_pool: int = 15, rrf_k: int = 60) -> list[tuple[PolicyChunk, float]]:
        #Reciprocal Rank Fusion (RRF) merging Dense FAISS and Sparse BM25 Rankings
        dense_hits = self.search_dense(query, top_k=candidate_pool)
        bm25_hits = self.search_bm25(query, top_k=candidate_pool)

        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, PolicyChunk] = {}

        for rank, (chunk, _) in enumerate(dense_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (chunk, _) in enumerate(bm25_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(chunk_map[cid], score) for cid, score in ranked]

    def search_reranked(self, query: str, recall_k: int = 10, 
                        final_top_k: int = 3, score_threshold: float = -4.0,
                        min_fallback_threshold: float = -7.0) -> list[tuple[PolicyChunk, float]]:
        #Stage 2 cross-encoder reranking over stage 1 top-20 hybrid candidates
        candidates = self.search_hybrid_rrf(query, top_k=recall_k, candidate_pool=recall_k)
        if not candidates:
            return []

        pairs = [(query, chunk.text) for chunk, _ in candidates]
        ce_scores = self.reranker.predict(pairs)

        reranked = sorted(
            zip([c for c, _ in candidates], [float(s) for s in ce_scores]),
            key=lambda x: x[1],
            reverse=True
        )

        #keep chunks above the primary relevance cutoff
        filtered = [(chunk, score) for chunk, score in reranked if score >= score_threshold][:final_top_k]

        #Fallback if nothing clears primary cutoff
        if not filtered and reranked and reranked[0][1] >= min_fallback_threshold:
            filtered = [reranked[0]]
        return filtered

#test retrieval with some queries
if __name__ == "__main__":
    chunks = load_and_chunk_policies("fintech_hybrid_rag_agent/policies")
    print(f"Loaded {len(chunks)} structured policy chunks")

    retriever = HybridPolicyRetriever(chunks)

    test_queries = [
        #1. Test exact policy code + threshold lookup (BM25 Good)
        "What are the restrictions for MCC 6051 and when is POL-ATO-204 cooldown shortened?",
        #2. Pure semantic paraphrase without policy codes (Dense good)
        "A user just turned off two-factor authentication from a brand-new phone and wants to cash out immediately.",
        #3. cross-policy edge case: Tier 1 KYC limit + ACH return + rapid crypto pass-through
        "A 30-day-old Tier-1 account had an ACH deposit bounce for insufficient funds after buying crypto within 15 minutes.",
        #4. Test query with no relevant documents
        "What is the company reimbursement policy for business travel meals and flights?",
    ]

    for q in test_queries:
        print("=" * 80)
        print(f"QUERY: {q}")

        #test time difference between hybrid search and hybrid + reranking
        t0 = time.perf_counter()
        rrf_top3 = retriever.search_hybrid_rrf(q, top_k=3, candidate_pool=20)
        t_rrf = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        ce_top3 = retriever.search_reranked(q, recall_k=8, final_top_k=3)
        t_ce = (time.perf_counter() - t1) * 1000


        print(f"- Stage 1 RRF Top 3 ({t_rrf:.1f} ms): {[(c.policy_code, round(s, 4)) for c, s in rrf_top3]}")
        print(f"- Stage 2 CE  Top 3 ({t_ce:.1f} ms): {[(c.policy_code, round(s, 3)) for c, s in ce_top3]}")