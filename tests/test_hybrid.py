from retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from tests.conftest import CORPUS, FakeEmbedder


def test_rrf_rewards_items_found_by_both_searches():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60)
    assert max(fused, key=fused.get) == "a"  # rank 1 + rank 2 beats rank 3 + rank 1
    assert fused["a"] > fused["b"] and fused["c"] > fused["b"]


def test_rrf_with_one_list_keeps_its_order():
    fused = reciprocal_rank_fusion([["x", "y", "z"]])
    assert sorted(fused, key=fused.get, reverse=True) == ["x", "y", "z"]


def test_retrieve_finds_the_right_chunk(loaded):
    store, chunk_store = loaded
    result = HybridRetriever(FakeEmbedder(), store, chunk_store).retrieve("how long is the warranty", 2)
    assert result.matches[0]["source"] == "policy.pdf" and result.matches[0]["page"] == 1
    assert result.best_dense_score > 0.2


class BlindStore:
    """A vector store whose search misses the invoice entirely (what vector search does with exact codes)."""

    def __init__(self, real):
        self.real = real

    def query(self, vector, top_k=4):
        return [m for m in self.real.query(vector, top_k=10) if m["source"] != "invoices.pdf"][:top_k]


def test_keyword_search_rescues_an_exact_code(loaded):
    """Vector search misses the invoice; only BM25 can find the chunk containing the code."""
    store, chunk_store = loaded
    retriever = HybridRetriever(FakeEmbedder(), BlindStore(store), chunk_store)
    result = retriever.retrieve("INV-4821", 3)
    assert any(m["source"] == "invoices.pdf" for m in result.matches)
    invoice = next(m for m in result.matches if m["source"] == "invoices.pdf")
    assert invoice["bm25_score"] > 0 and invoice["dense_score"] is None


def test_without_keyword_index_the_same_code_is_missed(store, chunk_store):
    from tests.conftest import CORPUS
    embedder = FakeEmbedder()
    store.upsert(CORPUS, embedder.embed_documents([c["text"] for c in CORPUS]))
    result = HybridRetriever(embedder, BlindStore(store), chunk_store).retrieve("INV-4821", 3)  # empty chunk_store
    assert all(m["source"] != "invoices.pdf" for m in result.matches)


def test_falls_back_to_vector_only_when_no_local_chunks(store, chunk_store):
    embedder = FakeEmbedder()
    store.upsert(CORPUS, embedder.embed_documents([c["text"] for c in CORPUS]))
    result = HybridRetriever(embedder, store, chunk_store).retrieve("warranty months", 2)  # chunk_store is empty
    assert result.matches and all(m["bm25_score"] == 0.0 for m in result.matches)


def test_index_rebuilds_after_new_chunks(loaded, chunk_store):
    store, chunk_store = loaded
    retriever = HybridRetriever(FakeEmbedder(), store, chunk_store)
    retriever.retrieve("warranty", 2)
    chunk_store.upsert([{"id": "new", "text": "zebra stripes pattern", "source": "z.pdf", "page": 1}])
    result = retriever.retrieve("zebra", 3)
    assert any(m["source"] == "z.pdf" for m in result.matches)


def test_top_k_is_respected(loaded):
    store, chunk_store = loaded
    assert len(HybridRetriever(FakeEmbedder(), store, chunk_store).retrieve("policy refunds", 3).matches) <= 3
