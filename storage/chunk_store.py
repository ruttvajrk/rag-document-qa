"""
chunk_store.py
--------------
A small local copy of every ingested chunk (text, file, page), kept in a
JSON-lines file.

Why it exists: Pinecone can only search by vector similarity. Keyword search
(BM25) needs the chunk text on our side, so we keep it here. Chunks are keyed by
the same deterministic ID as the Pinecone vectors, so re-ingesting a PDF
overwrites instead of duplicating.
"""

import json
import os
from typing import Dict, List


class ChunkStore:
    def __init__(self, path: str):
        self.path = path
        self._chunks: Dict[str, Dict] = {}
        self.revision = 0  # goes up on every change, so caches know to rebuild
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self._chunks[record["id"]] = record

    def upsert(self, records: List[Dict]) -> int:
        """records: [{"id", "text", "source", "page"}, ...]"""
        for record in records:
            self._chunks[record["id"]] = {
                "id": record["id"],
                "text": record["text"],
                "source": record["source"],
                "page": record["page"],
            }
        self._save()
        self.revision += 1
        return len(records)

    def _save(self) -> None:
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for record in self._chunks.values():
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)  # a crash mid-write cannot leave a half-written file

    def all(self) -> List[Dict]:
        return list(self._chunks.values())

    def get(self, chunk_id: str) -> Dict | None:
        return self._chunks.get(chunk_id)

    def __len__(self) -> int:
        return len(self._chunks)
