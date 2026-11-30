from retrieval.bm25 import BM25Index, content_terms, tokenize


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Invoice INV-4821, paid!") == ["invoice", "inv", "4821", "paid"]


def test_content_terms_drops_stopwords():
    assert content_terms("What is the warranty period?") == ["warranty", "period"]
    assert content_terms("What is it?") == []


def test_exact_rare_term_ranks_first():
    index = BM25Index(["the cat sat", "invoice 4821 paid", "the dog ran"])
    hits = index.search("4821", top_k=3)
    assert hits[0][0] == 1 and len(hits) == 1  # only the matching document is returned


def test_more_matching_terms_score_higher():
    index = BM25Index(["warranty twenty four months", "warranty only", "nothing relevant"])
    ranked = [i for i, _ in index.search("warranty months", 3)]
    assert ranked == [0, 1]


def test_empty_index_and_empty_query_are_safe():
    assert BM25Index([]).search("anything", 3) == []
    assert BM25Index(["text"]).search("the of and", 3) == []
