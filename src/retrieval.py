"""
retrieval.py - Hybrid retrieval (dense vector search + BM25 keyword search) with
optional cross-encoder reranking.

Dense search alone misses exact keyword/acronym matches (e.g. "PoS", "GPT-4").
BM25 alone misses paraphrases and synonyms. Combining both with Reciprocal Rank
Fusion (RRF) and then reranking the fused candidates with a cross-encoder gives
noticeably better top-k precision than either method alone, without needing any
extra API calls (everything here runs locally).
"""

import re
import logging
from typing import List, Dict, Optional

from langchain_core.documents import Document

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None

log = logging.getLogger("retrieval")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _doc_key(doc: Document) -> str:
    meta = doc.metadata or {}
    return meta.get("chunk_id") or f"{meta.get('source_file', '')}::{doc.page_content[:80]}"


def reciprocal_rank_fusion(ranked_lists: List[List[Document]], k_const: int = 60) -> List[Document]:
    """
    Merge multiple ranked lists of documents into one ranking. Each document's score
    is the sum of 1/(k_const + rank) across every list it appears in — documents that
    rank well in *both* dense and keyword search rise to the top.
    """
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            key = _doc_key(doc)
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k_const + rank + 1)
    ordered_keys = sorted(scores, key=lambda kk: scores[kk], reverse=True)
    return [doc_map[kk] for kk in ordered_keys]


class HybridRetriever:
    """
    Combines a Chroma vector store with an in-memory BM25 index over the same
    chunks. Call `.retrieve(query, k)` to get the top-k chunks.
    """

    def __init__(self, vectorstore, all_chunks: List[Document], rerank: bool = True):
        self.vectorstore = vectorstore
        self.all_chunks = all_chunks
        self.rerank_enabled = rerank
        self._cross_encoder = None

        self.bm25: Optional[BM25Okapi] = None
        if BM25Okapi is not None and all_chunks:
            corpus = [_tokenize(d.page_content) for d in all_chunks]
            if any(corpus):
                self.bm25 = BM25Okapi(corpus)
        elif BM25Okapi is None:
            log.warning("rank_bm25 not installed - falling back to dense-only retrieval.")

    def _get_cross_encoder(self):
        if self._cross_encoder is None:
            log.info("Loading reranker model (first run only - can take up to a minute)...")
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return self._cross_encoder

    def _bm25_search(self, query: str, fetch_k: int) -> List[Document]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.all_chunks[i] for i in ranked_idx[:fetch_k] if scores[i] > 0]

    def _cross_encoder_rerank(self, query: str, docs: List[Document]) -> List[Document]:
        if not docs:
            return docs
        try:
            ce = self._get_cross_encoder()
            pairs = [(query, d.page_content) for d in docs]
            scores = ce.predict(pairs)
            reranked = [d for _, d in sorted(zip(scores, docs), key=lambda p: p[0], reverse=True)]
            return reranked
        except Exception as e:
            log.warning(f"Cross-encoder reranking failed, using fused order instead: {e}")
            return docs

    def retrieve(
        self,
        query: str,
        k: int = 4,
        fetch_k: Optional[int] = None,
        mode: str = "hybrid",
        rerank: Optional[bool] = None,
    ) -> List[Document]:
        """
        mode: "hybrid" (default, dense+BM25 fused), "dense" (vector search only), or
        "bm25" (keyword search only) - mainly useful for the eval suite in eval/,
        which compares these against each other.
        rerank: overrides self.rerank_enabled for this call if given; leave as None
        to use the instance's default.
        """
        fetch_k = fetch_k or max(k * 3, 10)

        dense_hits = self.vectorstore.similarity_search(query, k=fetch_k) if mode in ("dense", "hybrid") else []
        bm25_hits = self._bm25_search(query, fetch_k) if mode in ("bm25", "hybrid") else []

        if mode == "dense":
            candidates = dense_hits
        elif mode == "bm25":
            candidates = bm25_hits
        else:
            candidates = reciprocal_rank_fusion([dense_hits, bm25_hits]) if bm25_hits else dense_hits

        candidates = candidates[:fetch_k]
        use_rerank = self.rerank_enabled if rerank is None else rerank
        if use_rerank:
            candidates = self._cross_encoder_rerank(query, candidates)

        return candidates[:k]
