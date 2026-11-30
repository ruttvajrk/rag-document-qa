import pytest
from fastapi.testclient import TestClient

import main
from tests.conftest import FakeEmbedder, FakeGenerator, FakeStore, make_pdf


@pytest.fixture
def client(tmp_path, monkeypatch):
    from pipeline import RAGPipeline
    from storage.chunk_store import ChunkStore

    store, generator = FakeStore(), FakeGenerator()

    def build():
        return RAGPipeline(embedder=FakeEmbedder(), store=store, generator=generator,
                           chunk_store=ChunkStore(str(tmp_path / "chunks.jsonl")))

    monkeypatch.setattr(main, "RAGPipeline", build)
    monkeypatch.setattr(main.config, "QUERY_LOG_DB", str(tmp_path / "log.db"))
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    with TestClient(main.app) as test_client:
        yield test_client


def upload(client, name="policy.pdf", data=None):
    data = data or make_pdf(["Warranty lasts twenty four months"])
    return client.post("/api/ingest", files=[("files", (name, data, "application/pdf"))])


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_upload_then_ask_returns_answer_sources_and_route(client):
    assert upload(client).json()["chunks_indexed"] == 1
    body = client.post("/api/ask", json={"question": "how many months is the warranty"}).json()
    assert body["route"] == "answer" and body["mode"] == "graph"
    assert body["sources"][0]["source"] == "policy.pdf"


def test_mode_can_be_chosen_per_request(client):
    upload(client)
    body = client.post("/api/ask", json={"question": "warranty months", "mode": "classic"}).json()
    assert body["mode"] == "classic"
    assert client.post("/api/ask", json={"question": "warranty", "mode": "bogus"}).status_code == 422


def test_empty_question_is_rejected(client):
    assert client.post("/api/ask", json={"question": "   "}).status_code == 400


def test_only_pdfs_are_accepted(client):
    assert upload(client, name="notes.txt", data=b"hello").status_code == 400


def test_uploads_can_be_disabled(client, monkeypatch):
    monkeypatch.setattr(main.config, "ALLOW_UPLOADS", False)
    assert upload(client).status_code == 403
    assert client.get("/api/config").json() == {"allow_uploads": False}


def test_oversized_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(main.config, "MAX_UPLOAD_MB", 0)
    assert upload(client).status_code == 413


def test_path_in_filename_cannot_escape_the_upload_folder(client, tmp_path):
    upload(client, name="../../evil.pdf")
    assert (tmp_path / "evil.pdf").exists() and not (tmp_path.parent / "evil.pdf").exists()


def test_stats_count_logged_questions(client):
    upload(client)
    client.post("/api/ask", json={"question": "warranty months"})
    assert client.get("/api/stats").json()["total_questions"] == 1
