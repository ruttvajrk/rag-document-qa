"""
ids.py
------
One place that decides a chunk's ID, so the vector store, the local chunk
store (used for keyword search) and the retriever all agree on it.

The ID is deterministic: the same file, page and chunk number always give the
same ID, so re-uploading a PDF overwrites its vectors instead of duplicating them.
"""

import hashlib
from typing import Dict


def chunk_id(metadata: Dict) -> str:
    key = f"{metadata.get('source')}|{metadata.get('page')}|{metadata.get('chunk_id')}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()
