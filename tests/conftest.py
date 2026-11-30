"""Shared fakes: a hashed bag-of-words embedder, an in-memory vector store and a recording generator."""
import math
import zlib

import pytest

from retrieval.bm25 import tokenize
from storage.chunk_store import ChunkStore
from vectorstores.ids import chunk_id

DIM = 64


def embed(text: str) -> list[float]:
    """Words that appear in both texts make the vectors closer, like a (very rough) real embedder."""
    vec = [0.0] * DIM
    for token in tokenize(text):
        vec[zlib.crc32(token.encode()) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeEmbedder:
    dimension = DIM

    def embed_documents(self, texts):
        return [embed(t) for t in texts]

    def embed_query(self, text):
        return embed(text)


class FakeStore:
    def __init__(self):
        self.items = {}
        self.upserts = 0

    def upsert(self, chunks, embeddings):
        for chunk, vector in zip(chunks, embeddings):
            meta = chunk["metadata"]
            self.items[chunk_id(meta)] = {"vector": vector, "text": chunk["text"],
                                          "source": meta["source"], "page": meta["page"]}
        self.upserts += len(chunks)
        return len(chunks)

    def query(self, vector, top_k=4):
        scored = []
        for item_id, item in self.items.items():
            cosine = sum(a * b for a, b in zip(vector, item["vector"]))
            scored.append({"id": item_id, "text": item["text"], "source": item["source"],
                           "page": item["page"], "score": cosine})
        scored.sort(key=lambda m: m["score"], reverse=True)
        return scored[:top_k]


class FakeGenerator:
    def __init__(self, answer="The answer is in the documents. [Source 1]"):
        self.answer = answer
        self.calls = []

    def generate(self, question, matches):
        self.calls.append((question, matches))
        return self.answer


def make_pdf(pages: list[str]) -> bytes:
    """Builds a tiny valid PDF with one line of text per page."""
    objects = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font_id = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
                       f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>")
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


CORPUS = [
    {"text": "The warranty covers manufacturing defects for twenty four months from purchase.",
     "metadata": {"source": "policy.pdf", "page": 1, "chunk_id": 0}},
    {"text": "Refunds are issued within fourteen days when the product is returned unused.",
     "metadata": {"source": "policy.pdf", "page": 2, "chunk_id": 0}},
    {"text": "Invoice number INV-4821 was paid on the third of March by bank transfer.",
     "metadata": {"source": "invoices.pdf", "page": 1, "chunk_id": 0}},
    {"text": "The cafeteria menu includes soup, salad and a daily vegetarian special.",
     "metadata": {"source": "handbook.pdf", "page": 7, "chunk_id": 0}},
]


@pytest.fixture
def chunk_store(tmp_path):
    return ChunkStore(str(tmp_path / "chunks.jsonl"))


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def generator():
    return FakeGenerator()


@pytest.fixture
def loaded(store, chunk_store):
    """A store and chunk store that both hold CORPUS."""
    embedder = FakeEmbedder()
    store.upsert(CORPUS, embedder.embed_documents([c["text"] for c in CORPUS]))
    chunk_store.upsert([{"id": chunk_id(c["metadata"]), "text": c["text"],
                         "source": c["metadata"]["source"], "page": c["metadata"]["page"]} for c in CORPUS])
    return store, chunk_store


@pytest.fixture
def pipeline(loaded, generator):
    from pipeline import RAGPipeline
    store, chunk_store = loaded
    return RAGPipeline(embedder=FakeEmbedder(), store=store, generator=generator, chunk_store=chunk_store)
