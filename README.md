# Real-Time Trust & Safety Risk Scoring Service

End-to-end production ML pipeline for real-time payment fraud and risk decisioning—covering imbalanced classifier training, probability calibration, slice-based fairness/error guardrails, progressive delivery (shadow + canary rollouts), and Prometheus observability.

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Governance (MLflow 3)"]
        A[(284k Imbalanced<br/>Transactions)] --> B[LightGBM +<br/>Platt Calibration]
        B --> C[Slice Audit &<br/>Guardrail Checks]
        C -->|Pass <1.5% FPR| D[(MLflow Model Registry<br/>@champion / @challenger)]
    end

    subgraph Release["CI/CD Packaging"]
        D -->|Build-Time Export| E[BentoML Model Store]
        E --> F[Slim Docker Image<br/>344 MB / ~234 MiB RAM]
    end

    subgraph Online["Production Serving & Progressive Delivery"]
        Client[Payment Gateway] -->|POST /predict| G[BentoML Async Service<br/>Pydantic v2 Validation]
        GB[(GrowthBook<br/>Feature Flags)] -.->|90% Shadow / 10% Canary| G
        G -->|Live Decision| Client
        G -.->|Async Shadow Pass| H[v2 Challenger Scorer]
        H -.->|Disagreement Logs| I[(Structured JSON Logs)]
        G & H -->|Scraped via Sidecar| J[Prometheus /metrics<br/>Latency & Score Drift]
    end
```

# Fintech Hybrid RAG Compliance Agent

## RAG Retrieval Quality & Latency Benchmarks

### 1. Retrieval Quality (18 Stratified Edge-Case Queries)

| Pipeline | Ragas Context Precision (ID) | Ragas Context Recall (ID) | Rank-Aware MAP@3 | OOD Abstention Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **1. Naive Dense (`BAAI/bge-small-en-v1.5`, Top-3)** | 0.3778 | 0.8333 | 0.8222 | 0.0000 |
| **2. Sparse Lexical (`BM25Okapi`, Top-3)** | 0.4222 | 0.8778 | 0.8333 | 0.0000 |
| **3. Stage 1 Hybrid RRF (`Dense + BM25`, Top-3)** | 0.4222 | **0.8889** | **0.8889** | 0.0000 |
| **4. Stage 2 Hybrid + Cross-Encoder (`ms-marco-MiniLM`, `-6.5` cutoff)** | **0.6778** | 0.8111 | 0.7778 | **1.0000** |

* **Key Takeaways:**
  * **+60.5% Relative Context Precision Lift:** Adding Stage-2 Cross-Encoder reranking (`recall_k=10` $\rightarrow$ `final_top_k=3`) raised Context Precision from `0.4222` to `0.6778` by promoting primary policy rules above lexical/semantic distractors.
  * **100% Out-of-Domain (OOD) Abstention:** Dual logit gating (`score_threshold = -6.5`, `min_fallback_threshold = -7.2`) eliminated false-positive policy retrieval on out-of-scope queries (`1.0000` vs. `0.0000` across single-stage retrievers), preventing downstream citation hallucination.

---

### 2. Systems Latency & LRU Caching Profile (CPU)

| Stage / Workload | Mean Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1a: Dense FAISS (Cold)** | 19.36 | 18.59 | 21.41 | Single BGE query embedding + `IndexFlatIP` scan |
| **Stage 1b: Sparse BM25** | 0.40 | 0.46 | 0.48 | Lexical scoring over 24 structured policy chunks |
| **Stage 1+2: Hybrid + Cross-Encoder (Cold, `recall_k=10`)** | 343.87 | 340.47 | 360.71 | ~94% compute spent in MiniLM cross-attention (`~32.4 ms`/pair) |
| **Stage 1+2: Cached Workload (`80%` Hit Rate)** | **97.22** | **0.00** | 358.99 | **71.7% mean latency reduction** via in-memory LRU result cache |