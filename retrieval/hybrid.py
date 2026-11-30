"""
hybrid.py
---------
Hybrid retrieval: run vector search (Pinecone) and keyword search (BM25) and
merge the two rankings with Reciprocal Rank Fusion (RRF).

RRF gives each chunk 1 / (k + rank) from every list it appears in and adds them
up. It only uses ranks, not scores, so it needs no tuning to compare cosine
similarity with BM25 (which are on completely different scales).
"""

from dataclasses import dataclass, field
from typing import Dict, List

from retrieval.bm25 import BM25Index


def reciprocal_rank_fusion(rankings: List[List[str]], k: int = 60) -> Dict[str, float]:
    fused: Dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (k + rank)
    return fused


@dataclass
class RetrievalResult:
    matches: List[Dict] = field(default_factory=list)
    best_dense_score: float = 0.0  # best cosine similarity among ALL vector candidates


class HybridRetriever:
    def __init__(self, embedder, store, chunk_store, candidates: int = 20, rrf_k: int = 60):
        self.embedder = embedder
        self.store = store
        self.chunk_store = chunk_store
        self.candidates = candidates
        self.rrf_k = rrf_k
        self._index: BM25Index | None = None
        self._index_revision = -1
        self._index_chunks: List[Dict] = []

    def _bm25(self) -> BM25Index | None:
        if len(self.chunk_store) == 0:
            return None  # nothing ingested locally yet: fall back to vector search only
        if self._index is None or self._index_revision != self.chunk_store.revision:
            self._index_chunks = self.chunk_store.all()
            self._index = BM25Index([c["text"] for c in self._index_chunks])
            self._index_revision = self.chunk_store.revision
        return self._index

    def retrieve(self, question: str, top_k: int) -> RetrievalResult:
        query_vector = self.embedder.embed_query(question)
        dense = self.store.query(query_vector, top_k=self.candidates)
        dense_by_id = {m["id"]: m for m in dense}
        rankings = [[m["id"] for m in dense]]

        bm25_scores: Dict[str, float] = {}
        index = self._bm25()
        if index is not None:
            for position, score in index.search(question, self.candidates):
                chunk = self._index_chunks[position]
                bm25_scores[chunk["id"]] = score
            rankings.append(list(bm25_scores))  # dict keeps insertion order = rank order

        fused = reciprocal_rank_fusion(rankings, self.rrf_k)
        ordered = sorted(fused, key=fused.get, reverse=True)[:top_k]

        matches = []
        for item_id in ordered:
            if item_id in dense_by_id:
                base = dict(dense_by_id[item_id])
                base["dense_score"] = base.get("score", 0.0)
            else:
                chunk = self.chunk_store.get(item_id)
                if chunk is None:
                    continue
                base = {"id": item_id, "text": chunk["text"], "source": chunk["source"],
                        "page": chunk["page"], "score": 0.0, "dense_score": None}
            base["bm25_score"] = round(bm25_scores.get(item_id, 0.0), 4)
            base["fusion_score"] = round(fused[item_id], 5)
            matches.append(base)

        best_dense = max((m.get("score", 0.0) for m in dense), default=0.0)
        return RetrievalResult(matches=matches, best_dense_score=best_dense)
