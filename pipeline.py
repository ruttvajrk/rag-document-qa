"""
pipeline.py
------------
Orchestrates the full RAG flow:

  INGEST:  PDF(s) -> load -> split into chunks -> embed -> upsert to Pinecone,
           and the chunk text is also saved locally for keyword search
  ASK:     two modes, chosen by PIPELINE_MODE or per request:
             "classic": question -> vector search -> generate
             "graph":   LangGraph flow (check question -> hybrid retrieve -> grade -> answer / refuse / clarify)

All parts (embedder, vector store, generator, ...) can be passed in, so tests run
with simple fakes and need no API keys, no model download and no network.
"""

import time
from typing import Dict, Optional

from config import config
from graph import build_graph
from retrieval.hybrid import HybridRetriever
from splitters.text_splitter import TextSplitter
from storage.chunk_store import ChunkStore
from vectorstores.ids import chunk_id

MODES = ("classic", "graph")


class RAGPipeline:
    def __init__(self, embedder=None, store=None, generator=None, splitter=None,
                 chunk_store=None, mode: Optional[str] = None):
        self.mode = mode or config.PIPELINE_MODE
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

        if embedder is None or store is None or generator is None:
            config.validate()
            # Imported here so the heavy libraries (torch, Pinecone, Groq) load only when really used.
            from embeddings.sentence_transformer import SentenceTransformerEmbedder
            from generators.groq_generator import GroqGenerator
            from vectorstores.pinecone_store import PineconeStore

            embedder = embedder or SentenceTransformerEmbedder(model_name=config.EMBEDDING_MODEL_NAME)
            store = store or PineconeStore(
                api_key=config.PINECONE_API_KEY,
                index_name=config.PINECONE_INDEX_NAME,
                dimension=embedder.dimension,
                cloud=config.PINECONE_CLOUD,
                region=config.PINECONE_REGION,
            )
            generator = generator or GroqGenerator(api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL)

        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.splitter = splitter or TextSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
        )
        self.chunk_store = chunk_store if chunk_store is not None else ChunkStore(config.CHUNK_STORE_PATH)
        self.retriever = HybridRetriever(
            self.embedder, self.store, self.chunk_store, candidates=config.RETRIEVAL_CANDIDATES
        )
        self.graph = build_graph(
            self.retriever, self.generator.generate, min_dense_score=config.MIN_DENSE_SCORE
        )

    # ------------------------------------------------------------------ ingest
    def ingest(self, source: str) -> int:
        """Ingest a PDF file or a folder of PDFs. Returns the number of chunks indexed."""
        from loaders.pdf_loader import PDFLoader

        print(f"[1/4] Loading PDF(s) from: {source}")
        documents = PDFLoader(source).load()
        print(f"      -> loaded {len(documents)} page(s) of text")

        print("[2/4] Splitting into chunks...")
        chunks = self.splitter.split_documents(documents)
        print(f"      -> created {len(chunks)} chunk(s)")

        print("[3/4] Generating embeddings...")
        embeddings = self.embedder.embed_documents([c["text"] for c in chunks])

        print("[4/4] Upserting to the vector store and the local keyword index...")
        count = self.store.upsert(chunks, embeddings)
        self.chunk_store.upsert(
            [
                {"id": chunk_id(c["metadata"]), "text": c["text"],
                 "source": c["metadata"]["source"], "page": c["metadata"]["page"]}
                for c in chunks
            ]
        )
        print(f"      -> indexed {count} chunk(s)")
        return count

    # ------------------------------------------------------------------- query
    def query(self, question: str, top_k: Optional[int] = None):
        """Vector-only retrieval (the classic path)."""
        top_k = top_k or config.TOP_K
        return self.store.query(self.embedder.embed_query(question), top_k=top_k)

    def ask(self, question: str, top_k: Optional[int] = None, mode: Optional[str] = None) -> Dict:
        """
        Returns:
            {"answer", "sources", "top_k", "mode", "route", "timing_ms": {...}}
            route is "answer", "refuse" or "clarify" in graph mode, and "classic" in classic mode.
        """
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        top_k = top_k or config.TOP_K
        return self._ask_graph(question, top_k) if mode == "graph" else self._ask_classic(question, top_k)

    def _ask_classic(self, question: str, top_k: int) -> Dict:
        started = time.perf_counter()
        matches = self.query(question, top_k=top_k)
        retrieval_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        answer = self.generator.generate(question, matches)
        generation_ms = (time.perf_counter() - started) * 1000
        return self._result(answer, matches, top_k, "classic", "classic", retrieval_ms, generation_ms)

    def _ask_graph(self, question: str, top_k: int) -> Dict:
        state = self.graph.invoke({"question": question, "top_k": top_k})
        return self._result(
            state["answer"], state.get("matches", []), top_k, "graph", state["route"],
            state.get("retrieval_ms", 0.0), state.get("generation_ms", 0.0),
        )

    @staticmethod
    def _result(answer, sources, top_k, mode, route, retrieval_ms, generation_ms) -> Dict:
        return {
            "answer": answer,
            "sources": sources,
            "top_k": top_k,
            "mode": mode,
            "route": route,
            "timing_ms": {
                "retrieval": round(retrieval_ms, 1),
                "generation": round(generation_ms, 1),
                "total": round(retrieval_ms + generation_ms, 1),
            },
        }
