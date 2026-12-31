from pathlib import Path
from retrieval.bm25_store import BM25Store
from retrieval.query_strategies import AdaptiveStrategySelector, ContextCompressor


def test_bm25_dedup_filter_and_delete(tmp_path: Path):
    store = BM25Store(index_path=tmp_path / "bm25.pkl")
    chunks = [
        {"chunk_id": "c1", "document_id": "d1", "page_number": 1, "text": "LangGraph orchestrates agentic RAG."},
        {"chunk_id": "c2", "document_id": "d2", "page_number": 2, "text": "ChromaDB stores vector embeddings."},
        {"chunk_id": "c3", "document_id": "d3", "page_number": 3, "text": "FastAPI serves REST endpoints."},
    ]
    store.add_chunks(chunks)
    store.add_chunks(chunks)  # duplicate should be ignored
    assert len(store.chunks) == 3

    res = store.search("LangGraph", top_k=5, filters={"document_ids": ["d1"]})
    assert len(res) == 1
    assert res[0]["chunk"]["chunk_id"] == "c1"

    removed = store.delete_document("d1")
    assert removed == 1
    assert len(store.chunks) == 2


def test_adaptive_strategy_selector():
    sel = AdaptiveStrategySelector()
    assert sel.select("Compare Doc A and Doc B") == "multi_query"
    assert sel.select("What is RAG?") == "hyde"
    assert sel.select("Explain architecture", filters={"document_ids": ["d1"]}) == "metadata_filtered"


def test_context_compressor():
    comp = ContextCompressor()
    docs = [
        {"id": "1", "text": "Duplicate sentence here."},
        {"id": "2", "text": "Duplicate sentence here."},
        {"id": "3", "text": "Another unique piece of context."},
    ]
    out = comp.compress(docs, max_chars=500)
    assert len(out) == 2
