import time
from typing import Dict, List, Optional
from .vector_store import VectorStore
from .bm25_store import BM25Store
from .query_strategies import (
    AdaptiveStrategySelector,
    ContextCompressor,
    HyDEGenerator,
    MultiQueryGenerator,
)
from reranking.cross_encoder import Reranker


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25_store: BM25Store, reranker: Reranker):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.reranker = reranker
        self.strategy_selector = AdaptiveStrategySelector()
        self.multi_query = MultiQueryGenerator()
        self.hyde = HyDEGenerator()
        self.compressor = ContextCompressor()

    def reciprocal_rank_fusion(
        self, vector_results: List[Dict], bm25_results: List[Dict], k: int = 60
    ) -> List[Dict]:
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict] = {}

        for rank, doc in enumerate(vector_results):
            doc_id = doc["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rank + k)
            chunk_map[doc_id] = doc

        for rank, item in enumerate(bm25_results):
            chunk = item["chunk"]
            doc_id = chunk["chunk_id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rank + k)
            if doc_id not in chunk_map:
                metadata = {
                    key: val
                    for key, val in chunk.items()
                    if key not in ("text", "chunk_id", "type")
                }
                chunk_map[doc_id] = {
                    "id": doc_id,
                    "text": chunk["text"],
                    "metadata": metadata,
                }

        fused = []
        for doc_id, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            doc = chunk_map[doc_id]
            doc["rrf_score"] = score
            fused.append(doc)
        return fused

    def _filter_vector_results(self, results: List[Dict], filters: Optional[Dict]) -> List[Dict]:
        if not filters:
            return results
        doc_ids = filters.get("document_ids")
        page = filters.get("page_number")
        section = filters.get("section_title")
        filtered = []
        for doc in results:
            meta = doc.get("metadata", {})
            if doc_ids and meta.get("document_id") not in doc_ids:
                continue
            if page is not None and meta.get("page_number") != page:
                continue
            if section and meta.get("section_title") != section:
                continue
            filtered.append(doc)
        return filtered

    def retrieve(
        self,
        query: str,
        filters: Optional[Dict] = None,
        strategy: Optional[str] = None,
        top_k: int = 5,
    ) -> Dict:
        timings: Dict = {}
        selected_strategy = strategy or self.strategy_selector.select(query, filters)
        timings["strategy_selected"] = selected_strategy

        queries = [query]
        dense_query = query
        if selected_strategy == "multi_query":
            queries = self.multi_query.generate(query)
        elif selected_strategy == "hyde":
            dense_query = self.hyde.generate(query)

        t0 = time.time()
        all_vector_res: List[Dict] = []
        all_bm25_res: List[Dict] = []
        seen_v, seen_b = set(), set()

        for idx, q in enumerate(queries):
            vq = dense_query if (idx == 0 and selected_strategy == "hyde") else q
            v_res = self._filter_vector_results(self.vector_store.search(vq, top_k=10), filters)
            for item in v_res:
                if item["id"] not in seen_v:
                    seen_v.add(item["id"])
                    all_vector_res.append(item)

            b_res = self.bm25_store.search(q, top_k=10, filters=filters)
            for item in b_res:
                cid = item["chunk"]["chunk_id"]
                if cid not in seen_b:
                    seen_b.add(cid)
                    all_bm25_res.append(item)

        t1 = time.time()
        timings["retrieval_sec"] = round(t1 - t0, 3)

        all_fused = self.reciprocal_rank_fusion(all_vector_res, all_bm25_res)
        if not all_fused:
            return {"chunks": [], "timings": timings, "strategy": selected_strategy}

        # Parent expansion
        fused_candidates = all_fused[:10]
        parent_ids = {
            doc.get("metadata", {}).get("parent_id")
            for doc in fused_candidates
            if doc.get("metadata", {}).get("parent_id")
        }
        if parent_ids:
            parents = self.vector_store.get_chunks_by_ids(list(parent_ids))
            parent_map = {p["id"]: p for p in parents}
            expanded, seen_parents = [], set()
            for doc in fused_candidates:
                pid = doc.get("metadata", {}).get("parent_id")
                if pid and pid in parent_map:
                    if pid not in seen_parents:
                        p_doc = parent_map[pid]
                        p_doc["rrf_score"] = doc.get("rrf_score", 0.0)
                        expanded.append(p_doc)
                        seen_parents.add(pid)
                else:
                    expanded.append(doc)
            fused_candidates = expanded

        t2 = time.time()
        reranked = self.reranker.rerank(query, fused_candidates, top_k=top_k)
        timings["reranking_sec"] = round(time.time() - t2, 3)

        compressed = self.compressor.compress(reranked, max_chars=3000)
        return {
            "chunks": compressed,
            "timings": timings,
            "strategy": selected_strategy,
        }
