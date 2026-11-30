from storage.chunk_store import ChunkStore
from vectorstores.ids import chunk_id


def rec(i, text="t"):
    return {"id": f"id{i}", "text": text, "source": "a.pdf", "page": i}


def test_chunks_survive_a_restart(tmp_path):
    path = str(tmp_path / "c.jsonl")
    ChunkStore(path).upsert([rec(1, "hello"), rec(2)])
    again = ChunkStore(path)
    assert len(again) == 2 and again.get("id1")["text"] == "hello"


def test_same_id_overwrites_instead_of_duplicating(chunk_store):
    chunk_store.upsert([rec(1, "old")])
    chunk_store.upsert([rec(1, "new")])
    assert len(chunk_store) == 1 and chunk_store.get("id1")["text"] == "new"


def test_revision_changes_on_every_upsert(chunk_store):
    before = chunk_store.revision
    chunk_store.upsert([rec(1)])
    assert chunk_store.revision == before + 1


def test_chunk_id_is_deterministic_and_distinguishes_chunks():
    meta = {"source": "a.pdf", "page": 1, "chunk_id": 0}
    assert chunk_id(meta) == chunk_id(dict(meta))
    assert chunk_id(meta) != chunk_id({**meta, "chunk_id": 1})
    assert chunk_id(meta) != chunk_id({**meta, "page": 2})
