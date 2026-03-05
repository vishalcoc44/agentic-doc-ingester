from __future__ import annotations

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from .config import settings
from .models import RetrievedChunk


def _tokenize(text: str) -> list[str]:
    return [token.strip().lower() for token in text.split() if token.strip()]


class Retriever:
    def __init__(self, index_path: Path | None = None) -> None:
        self.index_path = index_path or (settings.processed_dir / "doc_index.json")
        with self.index_path.open("r", encoding="utf-8") as f:
            self._chunks = json.load(f)
        self._by_id = {c["chunk_id"]: c for c in self._chunks}

        corpus = [_tokenize(c["text"]) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or settings.top_k
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]

        return [RetrievedChunk(**self._chunks[idx]) for idx, _ in ranked]

    def all_chunks(self) -> list[RetrievedChunk]:
        return [RetrievedChunk(**c) for c in self._chunks]

    def filter_contains(self, terms: list[str]) -> list[RetrievedChunk]:
        lowered = [t.lower() for t in terms]
        out: list[RetrievedChunk] = []
        for chunk in self._chunks:
            text_l = chunk["text"].lower()
            if all(t in text_l for t in lowered):
                out.append(RetrievedChunk(**chunk))
        return out

    def get_by_ids(self, chunk_ids: list[str]) -> list[RetrievedChunk]:
        return [RetrievedChunk(**self._by_id[cid]) for cid in chunk_ids if cid in self._by_id]
