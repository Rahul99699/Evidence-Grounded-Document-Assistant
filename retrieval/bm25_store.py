import pickle
from pathlib import Path
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi
from core.config import settings


class BM25Store:
    def __init__(self, index_path: Path | str = settings.BM25_INDEX_PATH):
        self.index_path = Path(index_path)
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Dict] = []
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self.bm25 = None
        else:
            tokenized_corpus = [self._tokenize(c["text"]) for c in self.chunks]
            self.bm25 = BM25Okapi(tokenized_corpus)
        self._save()

    def add_chunks(self, chunks: List[Dict]) -> None:
        if not chunks:
            return
        existing_ids = {c.get("chunk_id") for c in self.chunks}
        new_chunks = [c for c in chunks if c.get("chunk_id") not in existing_ids]
        if not new_chunks:
            return
        self.chunks.extend(new_chunks)
        self._rebuild_index()

    def delete_document(self, document_id: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.get("document_id") != document_id]
        removed = before - len(self.chunks)
        if removed > 0:
            self._rebuild_index()
        return removed

    def _matches_filters(self, chunk: Dict, filters: Optional[Dict]) -> bool:
        if not filters:
            return True
        doc_ids = filters.get("document_ids")
        if doc_ids and chunk.get("document_id") not in doc_ids:
            return False
        page = filters.get("page_number")
        if page is not None and chunk.get("page_number") != page:
            return False
        section = filters.get("section_title")
        if section and chunk.get("section_title") != section:
            return False
        return True

    def search(self, query: str, top_k: int = 5, filters: Optional[Dict] = None) -> List[Dict]:
        if not self.bm25 or not self.chunks:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        results = []
        for i, score in enumerate(scores):
            if score > 0 and self._matches_filters(self.chunks[i], filters):
                results.append({"chunk": self.chunks[i], "score": float(score)})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def _save(self) -> None:
        with open(self.index_path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25}, f)

    def _load(self) -> None:
        if self.index_path.exists():
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
                self.chunks = data.get("chunks", [])
                self.bm25 = data.get("bm25", None)
