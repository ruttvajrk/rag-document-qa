import pytest

from graph import REFUSAL_TEXT
from pipeline import RAGPipeline
from tests.conftest import FakeEmbedder, FakeGenerator, FakeStore, make_pdf


def test_graph_mode_answers_and_reports_route(pipeline, generator):
    result = pipeline.ask("how long does the warranty cover defects", mode="graph")
    assert result["mode"] == "graph" and result["route"] == "answer"
    assert result["answer"] == generator.answer
    assert result["sources"][0]["source"] == "policy.pdf"
    assert set(result["timing_ms"]) == {"retrieval", "generation", "total"}


def test_classic_mode_is_vector_only(pipeline):
    result = pipeline.ask("how long does the warranty cover defects", mode="classic")
    assert result["mode"] == "classic" and result["route"] == "classic"
    assert all("bm25_score" not in s for s in result["sources"])


def test_classic_mode_never_refuses_by_itself(pipeline, generator):
    """The old behaviour: whatever is retrieved goes to the LLM, which decides whether to refuse."""
    pipeline.ask("quantum entanglement experiments", mode="classic")
    assert len(generator.calls) == 1


def test_graph_mode_refuses_off_topic_questions_without_the_llm(pipeline, generator, monkeypatch):
    monkeypatch.setattr("config.config.MIN_DENSE_SCORE", 0.5, raising=False)
    strict = RAGPipeline(embedder=FakeEmbedder(), store=pipeline.store, generator=generator,
                         chunk_store=pipeline.chunk_store)
    from graph import build_graph
    strict.graph = build_graph(strict.retriever, generator.generate, min_dense_score=0.5)
    result = strict.ask("quantum entanglement experiments", mode="graph")
    assert result["route"] == "refuse" and result["answer"] == REFUSAL_TEXT
    assert generator.calls == []


def test_vague_question_gets_clarification(pipeline, generator):
    result = pipeline.ask("what is it", mode="graph")
    assert result["route"] == "clarify" and generator.calls == []


def test_unknown_mode_is_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline.ask("question about warranty", mode="magic")
    with pytest.raises(ValueError):
        RAGPipeline(embedder=FakeEmbedder(), store=FakeStore(), generator=FakeGenerator(), mode="nope")


def test_ingest_fills_both_the_vector_store_and_keyword_index(tmp_path, chunk_store):
    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(make_pdf(["Warranty lasts twenty four months", "Refunds take fourteen days"]))
    store, generator = FakeStore(), FakeGenerator()
    pipe = RAGPipeline(embedder=FakeEmbedder(), store=store, generator=generator, chunk_store=chunk_store)
    assert pipe.ingest(str(pdf)) == 2
    assert len(store.items) == 2 and len(chunk_store) == 2
    assert {c["page"] for c in chunk_store.all()} == {1, 2}
    answer = pipe.ask("how many months does the warranty last", mode="graph")
    assert answer["route"] == "answer" and answer["sources"][0]["page"] == 1


def test_reingesting_the_same_pdf_does_not_duplicate(tmp_path, chunk_store):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(make_pdf(["Only page about gardening"]))
    store = FakeStore()
    pipe = RAGPipeline(embedder=FakeEmbedder(), store=store, generator=FakeGenerator(), chunk_store=chunk_store)
    pipe.ingest(str(pdf))
    pipe.ingest(str(pdf))
    assert len(store.items) == 1 and len(chunk_store) == 1
