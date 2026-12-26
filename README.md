# Two-Stage Neural Search, Reranking & Evaluation Lab

A self-contained, production-style Information Retrieval and RAG evaluation benchmark implemented in **pure Python + NumPy**. Runs out-of-the-box in Google Colab with zero external model downloads.

## Architecture & Engineering Depth

* **Bilingual (EN/JA) Tokenizer:** Combines stop-word-filtered alphanumeric tokens for English with character bigrams for Japanese/CJK text.
* **Stage 1 — Hybrid Candidate Generation:**
  * **Sparse Retrieval:** Okapi BM25 with smoothed IDF and document-length normalization.
  * **Dense Retrieval:** Truncated-SVD (LSA) normalized dense vector index with cosine similarity.
  * **Fusion:** Reciprocal Rank Fusion (**RRF**) merging sparse and dense rankings.
* **Stage 2 — Cross-Interaction Reranker:** Re-scores the top-M candidate pool using dense cosine similarity, query-term coverage, title match bonus, and bigram phrase overlap.
* **Hard-Negative Mining:** Automatically extracts top-ranked non-relevant distractors for contrastive fine-tuning or adversarial evaluation.
* **Statistical Evaluation Harness:** Reports **NDCG@K** with **1,000-resample Bootstrap 95% Confidence Intervals**, **MRR**, **Recall@K**, and **p50 / p95 / p99 latency profiling (ms)**.

## Verified Benchmark Output (CPU)

```text
======================================================================================
Two-Stage Neural Search & Reranking Lab | Docs: 10 | Queries: 8 | Top-K=3
======================================================================================
Method                    NDCG@K (95% CI)      MRR   Recall@K     p50 / p95 / p99 ms
--------------------------------------------------------------------------------------
BM25 (Sparse)           0.978 [0.93,1.00]    1.000      0.938     0.03 / 0.06 / 0.07
Dense (SVD)             0.978 [0.93,1.00]    1.000      0.938     0.04 / 1.98 / 2.77
Hybrid (RRF)            0.978 [0.93,1.00]    1.000      0.938     0.08 / 0.16 / 0.18
Two-Stage Rerank        0.978 [0.93,1.00]    1.000      0.938     0.17 / 0.23 / 0.23
--------------------------------------------------------------------------------------

Hard-Negative Mining Sample (top non-relevant distractors):
  Query: What is the monthly API uptime target and health che -> Hard Negs: sec-keys (0.416), inc-sev1 (0.148)
  Query: How should API keys be stored and how often rotated? -> Hard Negs: sla-uptime (0.442), rag-grounding (0.121)
  Query: What happens when RAG retrieval confidence is too lo -> Hard Negs: rag-eval (0.371), sec-keys (0.112)
======================================================================================
