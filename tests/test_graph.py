from graph import CLARIFY_TEXT, REFUSAL_TEXT, build_graph
from retrieval.hybrid import HybridRetriever, RetrievalResult
from tests.conftest import FakeEmbedder


class SpyRetriever:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def retrieve(self, question, top_k):
        self.calls += 1
        return self.result


MATCH = {"id": "1", "text": "Warranty is 24 months.", "source": "policy.pdf", "page": 1, "score": 0.7}


def run(question, retriever, generate, min_score=0.15):
    return build_graph(retriever, generate, min_dense_score=min_score).invoke({"question": question, "top_k": 4})


def test_vague_question_asks_for_clarification_without_searching():
    retriever = SpyRetriever(RetrievalResult([MATCH], 0.9))
    calls = []
    state = run("what is it?", retriever, lambda q, m: calls.append(1) or "x")
    assert state["route"] == "clarify" and state["answer"] == CLARIFY_TEXT
    assert retriever.calls == 0 and calls == []  # no search and no LLM call spent


def test_irrelevant_documents_are_refused_without_calling_the_llm():
    retriever = SpyRetriever(RetrievalResult([MATCH], 0.05))
    calls = []
    state = run("who won the world cup", retriever, lambda q, m: calls.append(1) or "x")
    assert state["route"] == "refuse" and state["answer"] == REFUSAL_TEXT
    assert calls == []


def test_no_matches_is_refused():
    state = run("warranty length", SpyRetriever(RetrievalResult([], 0.0)), lambda q, m: "x")
    assert state["route"] == "refuse"


def test_relevant_documents_are_answered_from_the_matches():
    seen = {}

    def generate(question, matches):
        seen["matches"] = matches
        return "24 months [Source 1]"

    state = run("how long is the warranty", SpyRetriever(RetrievalResult([MATCH], 0.7)), generate)
    assert state["route"] == "answer" and state["answer"] == "24 months [Source 1]"
    assert seen["matches"] == [MATCH]
    assert state["retrieval_ms"] >= 0 and state["generation_ms"] >= 0


def test_threshold_boundary_is_inclusive():
    state = run("warranty length", SpyRetriever(RetrievalResult([MATCH], 0.15)), lambda q, m: "ok", min_score=0.15)
    assert state["route"] == "answer"


def test_end_to_end_with_the_real_retriever(loaded):
    store, chunk_store = loaded
    retriever = HybridRetriever(FakeEmbedder(), store, chunk_store)
    state = run("how long does the warranty cover defects", retriever, lambda q, m: m[0]["source"])
    assert state["route"] == "answer" and state["answer"] == "policy.pdf"
    off_topic = run("quantum entanglement experiments", retriever, lambda q, m: "x", min_score=0.3)
    assert off_topic["route"] == "refuse"


def test_graph_has_the_expected_nodes():
    compiled = build_graph(SpyRetriever(RetrievalResult()), lambda q, m: "", 0.1)
    names = set(compiled.get_graph().nodes)
    assert {"check_question", "retrieve", "grade", "generate", "refuse", "clarify"} <= names
