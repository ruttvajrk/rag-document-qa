"""
graph.py
--------
The question-answering flow as a LangGraph state machine.

        START
          |
    check_question ---- too vague ----> clarify ------> END
          |
       retrieve   (hybrid: vector + keyword, merged)
          |
        grade ------- not relevant ---> refuse -------> END
          |
       generate   (LLM answers from the retrieved chunks only)
          |
         END

Why a graph and not one function: each step is small and can be tested alone,
and the decisions (clarify / refuse / answer) are explicit edges instead of
`if` statements buried in the middle of a long function.

The decisions are deliberately rule-based, not extra LLM calls: they cost no
tokens and no latency, they behave the same every time, and they can be unit-tested.
"""

import time
from typing import Callable, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from retrieval.bm25 import content_terms

REFUSAL_TEXT = "I don't have enough information to answer that."
CLARIFY_TEXT = (
    "Your question is too short or vague for me to search the documents. "
    "Could you add the topic, name or term you mean?"
)


class RAGState(TypedDict, total=False):
    question: str
    top_k: int
    next_step: str          # used by the conditional edges
    matches: List[Dict]
    best_dense_score: float
    route: str              # final decision: "answer", "refuse" or "clarify"
    answer: str
    retrieval_ms: float
    generation_ms: float


def build_graph(retriever, generate: Callable[[str, List[Dict]], str],
                min_dense_score: float, min_question_terms: int = 1):
    """
    Args:
        retriever: object with retrieve(question, top_k) -> RetrievalResult
        generate: function (question, matches) -> answer text
        min_dense_score: if even the best vector match is below this cosine
            similarity, the documents are treated as not relevant and we refuse.
        min_question_terms: a question with fewer content words than this is
            treated as too vague to search for.
    """

    def check_question(state: RAGState) -> RAGState:
        enough = len(content_terms(state["question"])) >= min_question_terms
        return {"next_step": "search" if enough else "clarify"}

    def clarify(state: RAGState) -> RAGState:
        return {"route": "clarify", "answer": CLARIFY_TEXT, "matches": [],
                "retrieval_ms": 0.0, "generation_ms": 0.0}

    def retrieve(state: RAGState) -> RAGState:
        started = time.perf_counter()
        result = retriever.retrieve(state["question"], state["top_k"])
        return {"matches": result.matches, "best_dense_score": result.best_dense_score,
                "retrieval_ms": (time.perf_counter() - started) * 1000}

    def grade(state: RAGState) -> RAGState:
        relevant = bool(state["matches"]) and state["best_dense_score"] >= min_dense_score
        return {"next_step": "generate" if relevant else "refuse"}

    def refuse(state: RAGState) -> RAGState:
        return {"route": "refuse", "answer": REFUSAL_TEXT, "generation_ms": 0.0}

    def generate_answer(state: RAGState) -> RAGState:
        started = time.perf_counter()
        answer = generate(state["question"], state["matches"])
        return {"route": "answer", "answer": answer,
                "generation_ms": (time.perf_counter() - started) * 1000}

    graph = StateGraph(RAGState)
    graph.add_node("check_question", check_question)
    graph.add_node("clarify", clarify)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("refuse", refuse)
    graph.add_node("generate", generate_answer)

    graph.add_edge(START, "check_question")
    graph.add_conditional_edges("check_question", lambda s: s["next_step"],
                                {"search": "retrieve", "clarify": "clarify"})
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", lambda s: s["next_step"],
                                {"generate": "generate", "refuse": "refuse"})
    graph.add_edge("clarify", END)
    graph.add_edge("refuse", END)
    graph.add_edge("generate", END)
    return graph.compile()
