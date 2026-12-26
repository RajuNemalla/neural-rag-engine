"""
Two-Stage Neural Search, Reranking & Evaluation Lab
---------------------------------------------------
A self-contained, production-style Information Retrieval & RAG benchmark
implemented in pure Python + NumPy (runs out-of-the-box in Google Colab).

Architecture & Engineering Depth:
  1. Bilingual (EN/JA) tokenizer (alphanumeric words + CJK character bigrams)
  2. Sparse Retriever: Okapi BM25 with smoothed IDF & length normalization
  3. Dense Retriever: Truncated-SVD (LSA) normalized dense vector index
  4. Hybrid Fusion: Reciprocal Rank Fusion (RRF) combining Sparse + Dense
  5. Stage-2 Reranker: Cross-interaction scorer over top-M fused candidates
     (lexical proximity, exact phrase bonus, bigram overlap, dense cosine)
  6. Hard-Negative Mining: Extracts top-ranked non-relevant distractors
  7. Statistical Eval Harness:
       - NDCG@K, MRR, Recall@K
       - Bootstrap 95% Confidence Intervals (1,000 resamples)
       - p50 / p95 / p99 retrieval latency profiling (ms)

Usage (Google Colab or Python 3.9+):
  pip install numpy
  python neural_rag_engine.py
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    lang: str = "en"


@dataclass(frozen=True)
class EvalQuery:
    query: str
    # doc_id -> graded relevance (2 = highly relevant, 1 = partial, 0 = irrelevant)
    relevance: Dict[str, int]
    lang: str = "en"


# ---------------------------------------------------------------------------
# 2. Bilingual (EN/JA) Tokenizer
# ---------------------------------------------------------------------------

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "for",
    "on", "with", "at", "by", "from", "and", "or", "what", "which", "who",
    "how", "does", "do", "can", "it", "be", "as", "that", "this",
}

_EN_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")


def tokenize(text: str) -> List[str]:
    lower = text.lower()
    tokens: List[str] = []
    for w in _EN_RE.findall(lower):
        if len(w) > 1 and w not in STOP_WORDS:
            tokens.append(w)
    for run in _CJK_RE.findall(lower):
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


# ---------------------------------------------------------------------------
# 3. Two-Stage Retrieval Engine (BM25 + Dense SVD + RRF + Reranker)
# ---------------------------------------------------------------------------

class TwoStageSearchEngine:
    """
    Stage 1: Sparse BM25 + Dense SVD embeddings fused via Reciprocal Rank Fusion
    Stage 2: Cross-interaction reranker over the top-M candidate pool
    """

    def __init__(
        self,
        docs: Sequence[Document],
        dense_dim: int = 8,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.docs = list(docs)
        self.n_docs = len(self.docs)
        self.k1 = bm25_k1
        self.b = bm25_b

        self.doc_texts = [f"{d.title}. {d.text}" for d in self.docs]
        self.doc_tokens = [tokenize(t) for t in self.doc_texts]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, self.n_docs)

        # Vocabulary & Document Frequency
        self.df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                self.df[term] += 1

        self.vocab: Dict[str, int] = {t: i for i, t in enumerate(sorted(self.df.keys()))}
        self.vocab_size = len(self.vocab)

        # Build TF-IDF Matrix & Dense SVD Embeddings (LSA)
        tfidf_mat = np.zeros((self.n_docs, self.vocab_size), dtype=np.float64)
        for d_idx, freq in enumerate(self.doc_freqs):
            for term, tf in freq.items():
                v_idx = self.vocab[term]
                idf = self._tfidf_idf(term)
                tfidf_mat[d_idx, v_idx] = (1.0 + math.log(tf)) * idf

        # L2 normalize rows before SVD
        row_norms = np.linalg.norm(tfidf_mat, axis=1, keepdims=True)
        row_norms = np.where(row_norms == 0, 1.0, row_norms)
        self.tfidf_norm = tfidf_mat / row_norms

        u, s, vt = np.linalg.svd(self.tfidf_norm, full_matrices=False)
        k = max(1, min(dense_dim, s.shape[0]))
        self.svd_proj = vt[:k, :].T * s[:k]  # (V, k)
        dense_docs = u[:, :k] * s[:k]         # (N, k)
        d_norms = np.linalg.norm(dense_docs, axis=1, keepdims=True)
        self.dense_docs = dense_docs / np.where(d_norms == 0, 1.0, d_norms)

    def _bm25_idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def _tfidf_idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.n_docs + 1.0) / (df + 1.0)) + 1.0

    def _encode_dense_query(self, q_tokens: List[str]) -> np.ndarray:
        vec = np.zeros(self.vocab_size, dtype=np.float64)
        q_freq = Counter(q_tokens)
        for term, tf in q_freq.items():
            if term in self.vocab:
                vec[self.vocab[term]] = (1.0 + math.log(tf)) * self._tfidf_idf(term)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        dense_q = vec @ self.svd_proj
        q_norm = np.linalg.norm(dense_q)
        return dense_q / q_norm if q_norm > 0 else dense_q

    def search_bm25(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        q_tokens = tokenize(query)
        scores: List[Tuple[str, float]] = []
        for idx, freq in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            for term in q_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self._bm25_idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append((self.docs[idx].doc_id, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def search_dense(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        q_vec = self._encode_dense_query(tokenize(query))
        sims = self.dense_docs @ q_vec
        order = np.argsort(sims)[::-1][:top_k]
        return [(self.docs[int(i)].doc_id, float(sims[int(i)])) for i in order]

    def search_rrf(
        self, query: str, top_k: int = 5, rrf_k: int = 60, pool: int = 8
    ) -> List[Tuple[str, float]]:
        bm25_res = self.search_bm25(query, top_k=pool)
        dense_res = self.search_dense(query, top_k=pool)
        fused: Dict[str, float] = {}
        for rank, (doc_id, _) in enumerate(bm25_res, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (doc_id, _) in enumerate(dense_res, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def rerank(
        self, query: str, candidates: Sequence[Tuple[str, float]], top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Stage-2 Cross-Interaction Reranker combining:
          - Dense semantic cosine similarity
          - Normalized query-term coverage
          - Title match bonus
          - Bigram overlap (phrase-level proximity)
        """
        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) > 1 else set()
        q_vec = self._encode_dense_query(q_tokens)

        id_to_idx = {d.doc_id: i for i, d in enumerate(self.docs)}
        scored: List[Tuple[str, float]] = []

        for doc_id, rrf_score in candidates:
            idx = id_to_idx[doc_id]
            d_toks = self.doc_tokens[idx]
            d_set = set(d_toks)
            title_set = set(tokenize(self.docs[idx].title))

            coverage = len(q_set & d_set) / max(1, len(q_set))
            title_hit = len(q_set & title_set) / max(1, len(q_set))
            d_bigrams = set(zip(d_toks, d_toks[1:])) if len(d_toks) > 1 else set()
            bigram_overlap = len(q_bigrams & d_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            dense_cos = float(self.dense_docs[idx] @ q_vec)

            score = (
                0.38 * dense_cos
                + 0.30 * coverage
                + 0.20 * bigram_overlap
                + 0.12 * title_hit
                + 1.2 * rrf_score
            )
            scored.append((doc_id, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def search_two_stage(
        self, query: str, top_k: int = 3, candidate_pool: int = 6
    ) -> List[Tuple[str, float]]:
        candidates = self.search_rrf(query, top_k=candidate_pool, pool=8)
        return self.rerank(query, candidates, top_k=top_k)

    def mine_hard_negatives(
        self, eval_query: EvalQuery, top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """Finds top-ranked non-relevant documents for contrastive training/eval."""
        results = self.search_two_stage(eval_query.query, top_k=top_k + 3, candidate_pool=8)
        return [
            (doc_id, score)
            for doc_id, score in results
            if eval_query.relevance.get(doc_id, 0) == 0
        ][:2]


# ---------------------------------------------------------------------------
# 4. Statistical Evaluation Metrics & Bootstrap 95% CI
# ---------------------------------------------------------------------------

def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    return sum(
        (2 ** rel - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(relevances[:k], start=1)
        if rel > 0
    )


def ndcg_at_k(retrieved_ids: Sequence[str], rel_map: Dict[str, int], k: int) -> float:
    rels = [rel_map.get(doc_id, 0) for doc_id in retrieved_ids[:k]]
    ideal = sorted(rel_map.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg_at_k(rels, k) / idcg if idcg > 0 else 0.0


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float, float]:
    arr = np.array(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for i in range(n_boot):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = np.mean(sample)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_method(
    engine: TwoStageSearchEngine,
    queries: Sequence[EvalQuery],
    method: str,
    top_k: int = 3,
) -> Dict[str, object]:
    fn_map = {
        "BM25 (Sparse)": lambda q: engine.search_bm25(q, top_k=top_k),
        "Dense (SVD)": lambda q: engine.search_dense(q, top_k=top_k),
        "Hybrid (RRF)": lambda q: engine.search_rrf(q, top_k=top_k),
        "Two-Stage Rerank": lambda q: engine.search_two_stage(q, top_k=top_k),
    }
    search_fn = fn_map[method]

    ndcgs, mrrs, recalls, lats_ms = [], [], [], []
    for eq in queries:
        t0 = time.perf_counter()
        res = search_fn(eq.query)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)

        ids = [d for d, _ in res]
        relevant_keys = {d for d, r in eq.relevance.items() if r > 0}

        ndcgs.append(ndcg_at_k(ids, eq.relevance, top_k))
        recalls.append(len(set(ids) & relevant_keys) / max(1, len(relevant_keys)))

        rr = 0.0
        for rank, doc_id in enumerate(ids, start=1):
            if eq.relevance.get(doc_id, 0) > 0:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    ndcg_mean, ndcg_lo, ndcg_hi = bootstrap_ci(ndcgs)
    return {
        "ndcg": ndcg_mean,
        "ndcg_ci": (ndcg_lo, ndcg_hi),
        "mrr": float(np.mean(mrrs)),
        "recall": float(np.mean(recalls)),
        "p50": float(np.percentile(lats_ms, 50)),
        "p95": float(np.percentile(lats_ms, 95)),
        "p99": float(np.percentile(lats_ms, 99)),
    }


# ---------------------------------------------------------------------------
# 5. Bilingual Corpus & Graded Relevance Golden Set
# ---------------------------------------------------------------------------

CORPUS: List[Document] = [
    Document("sla-uptime", "API Availability SLA",
             "Monthly API uptime target is 99.9% excluding scheduled maintenance. "
             "Regional health probes run every 60 seconds with automatic failover."),
    Document("sla-maint-ja", "計画メンテナンス規定",
             "計画メンテナンスには少なくとも24時間前の通知が必要です。"
             "緊急セキュリティパッチは最大2時間の停止が許容されます。", "ja"),
    Document("sec-keys", "API Key Rotation Policy",
             "Production API keys must be stored in environment variables or secret managers "
             "and rotated every 90 days. Never commit secrets to git."),
    Document("sec-pii", "PII Masking & Logging",
             "Personally identifiable information must be masked before writing application logs. "
             "Audit logs retain request IDs and latency without raw payloads."),
    Document("rag-grounding", "RAG Grounding Specification",
             "Every factual claim in an answer must cite the retrieved chunk ID inline. "
             "If retrieval confidence is below threshold, the assistant must refuse to speculate."),
    Document("rag-eval", "Retrieval Evaluation Protocol",
             "Offline evaluation benchmarks BM25, dense embeddings, and rerankers using "
             "NDCG@K, MRR, Recall@K, and bootstrap 95% confidence intervals."),
    Document("inc-sev1", "Severity-1 Incident Response",
             "Sev-1 production outages trigger a 15-minute initial response target 24/7. "
             "Incident commanders post status updates every 30 minutes."),
    Document("inc-sev2", "Severity-2 Support SLA",
             "Sev-2 degraded-performance issues receive an initial engineering response "
             "within 2 business hours and root-cause summaries within 5 days."),
    Document("deploy-ja", "本番デプロイ手順",
             "本番環境へのデプロイはCIテストとコードレビュー承認後にのみ実行できます。"
             "ロールバック手順はリリース前に必ず確認してください。", "ja"),
    Document("ml-drift", "Model Drift & PSI Alerts",
             "Production tabular models track Population Stability Index (PSI) weekly. "
             "Features exceeding PSI 0.25 trigger retraining and calibration checks."),
]

GOLDEN_SET: List[EvalQuery] = [
    EvalQuery("What is the monthly API uptime target and health check interval?", {"sla-uptime": 2}),
    EvalQuery("How should API keys be stored and how often rotated?", {"sec-keys": 2, "sec-pii": 1}),
    EvalQuery("What happens when RAG retrieval confidence is too low?", {"rag-grounding": 2}),
    EvalQuery("How do we evaluate rerankers with statistical confidence intervals?", {"rag-eval": 2}),
    EvalQuery("Severity-1 outage response target time", {"inc-sev1": 2, "inc-sev2": 1}),
    EvalQuery("What PSI threshold triggers model retraining?", {"ml-drift": 2}),
    EvalQuery("計画メンテナンスの通知期限は？", {"sla-maint-ja": 2}, "ja"),
    EvalQuery("本番デプロイの前に必要な承認と手順は？", {"deploy-ja": 2}, "ja"),
]


def main() -> None:
    top_k = 3
    engine = TwoStageSearchEngine(CORPUS, dense_dim=8)

    print("=" * 86)
    print(
        f"Two-Stage Neural Search & Reranking Lab | Docs: {len(CORPUS)} | "
        f"Queries: {len(GOLDEN_SET)} | Top-K={top_k}"
    )
    print("=" * 86)
    print(
        f"{'Method':<18} {'NDCG@K (95% CI)':>22} {'MRR':>8} {'Recall@K':>10} {'p50 / p95 / p99 ms':>22}"
    )
    print("-" * 86)

    for method in ("BM25 (Sparse)", "Dense (SVD)", "Hybrid (RRF)", "Two-Stage Rerank"):
        m = evaluate_method(engine, GOLDEN_SET, method=method, top_k=top_k)
        lo, hi = m["ndcg_ci"]
        ci_str = f"{m['ndcg']:.3f} [{lo:.2f},{hi:.2f}]"
        lat_str = f"{m['p50']:.2f} / {m['p95']:.2f} / {m['p99']:.2f}"
        print(
            f"{method:<18} {ci_str:>22} {m['mrr']:>8.3f} {m['recall']:>10.3f} {lat_str:>22}"
        )

    print("-" * 86)
    print("\nHard-Negative Mining Sample (top non-relevant distractors):")
    for eq in GOLDEN_SET[:3]:
        hard_negs = engine.mine_hard_negatives(eq, top_k=3)
        neg_str = ", ".join(f"{d} ({s:.3f})" for d, s in hard_negs)
        print(f"  Query: {eq.query[:52]:<52} -> Hard Negs: {neg_str}")
    print("=" * 86)


if __name__ == "__main__":
    main()
