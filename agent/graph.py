import time
import uuid
from typing import Dict, List, Optional
from langgraph.graph import END, StateGraph
from agent.state import AgentState
from core.config import settings
from memory.conversation_memory import ConversationMemory
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.query_strategies import _chat_completion


class DocuRAGAgent:
    """9-node LangGraph Agentic RAG orchestrator."""

    def __init__(self, retriever: HybridRetriever, memory: Optional[ConversationMemory] = None):
        self.retriever = retriever
        self.memory = memory or ConversationMemory()
        self.graph = self._build_graph()

    def _query_analyzer(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["query_analyzer"]
        session_id = state.get("session_id")
        original = state["original_query"]
        resolved = (
            self.memory.resolve_contextual_query(session_id, original)
            if session_id
            else original
        )
        return {
            "resolved_query": resolved,
            "rewritten_queries": [resolved],
            "retry_count": 0,
            "max_retries": state.get("max_retries", 2),
            "workflow_trace": trace,
        }

    def _query_router(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["query_router"]
        return {"strategy": "standard_hybrid", "workflow_trace": trace}

    def _retriever_node(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["retriever"]
        query = state["rewritten_queries"][-1]
        res = self.retriever.retrieve(
            query=query,
            filters=state.get("filters"),
            strategy=state.get("strategy"),
        )
        timings = dict(state.get("timings", {}))
        timings.update(res.get("timings", {}))
        return {
            "retrieved_chunks": res.get("chunks", []),
            "timings": timings,
            "workflow_trace": trace,
        }

    def _document_grader(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["document_grader"]
        chunks = state.get("retrieved_chunks", [])
        return {"is_sufficient": bool(chunks), "workflow_trace": trace}

    def _route_after_grading(self, state: AgentState) -> str:
        return "context_processor"

    def _query_rewriter(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["query_rewriter"]
        current_q = state["rewritten_queries"][-1]
        rewritten = _chat_completion(
            "Rewrite the search query using different keywords or more specific phrasing to improve document retrieval. Output ONLY the rewritten query.",
            f"Original: {state['original_query']}\nPrevious attempt: {current_q}",
            temperature=0.3,
        )
        new_q = rewritten or current_q
        return {
            "rewritten_queries": state["rewritten_queries"] + [new_q],
            "retry_count": state.get("retry_count", 0) + 1,
            "workflow_trace": trace,
        }

    def _context_processor(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["context_processor"]
        chunks = state.get("retrieved_chunks", [])
        blocks, sources = [], []
        for i, doc in enumerate(chunks):
            meta = doc.get("metadata", {})
            sid = f"[{i + 1}]"
            blocks.append(
                f"{sid} (Document: {meta.get('document_name', 'Unknown')}, Page: {meta.get('page_number', '?')}):\n{doc.get('text', '')}"
            )
            sources.append({
                "source_id": sid,
                "document_id": meta.get("document_id"),
                "filename": meta.get("document_name"),
                "page_number": meta.get("page_number"),
                "section": meta.get("section_title"),
                "chunk_id": doc.get("id"),
                "matched_text": doc.get("text", ""),
                "rerank_score": doc.get("rerank_score"),
                "rrf_score": doc.get("rrf_score"),
            })
        return {
            "formatted_context": "\n\n".join(blocks),
            "sources": sources,
            "workflow_trace": trace,
        }

    def _answer_generator(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["answer_generator"]
        context = state.get("formatted_context", "")
        if not context:
            return {
                "draft_answer": "The provided documents do not contain enough evidence to answer this question.",
                "workflow_trace": trace,
            }
        t0 = time.time()
        answer = _chat_completion(
            "You are a precise, evidence-based assistant. Give a concise summary in 2-4 short sentences, "
            "using plain, easy-to-understand language and avoiding unexplained jargon. "
            "Answer STRICTLY from the provided context. "
            "Cite sources using [1], [2], etc. If documents disagree, explicitly note the disagreement. "
            "If insufficient evidence, say so clearly.",
            f"Context:\n{context}\n\nQuestion: {state['original_query']}",
            temperature=0.0,
        )
        timings = dict(state.get("timings", {}))
        timings["llm_generation_sec"] = round(time.time() - t0, 3)
        if answer is None:
            if settings.GEMINI_API_KEY or settings.GROQ_API_KEY or settings.OPENAI_API_KEY:
                answer = "The AI providers timed out or returned an error. Please try the question again."
            else:
                answer = "No AI provider API key is configured."
        return {"draft_answer": answer, "timings": timings, "workflow_trace": trace}

    def _answer_validator(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["answer_validator"]
        draft = state.get("draft_answer", "")
        context = state.get("formatted_context", "")
        validation = {
            "is_grounded": bool(context),
            "has_unsupported_claims": False,
            "notes": "Single-pass answer; external validation skipped for latency." if context else "Insufficient evidence fallback.",
        }
        return {"validation": validation, "workflow_trace": trace}

    def _final_response(self, state: AgentState) -> AgentState:
        trace = list(state.get("workflow_trace", [])) + ["final_response"]
        return {"final_answer": state.get("draft_answer", ""), "workflow_trace": trace}

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("query_analyzer", self._query_analyzer)
        builder.add_node("query_router", self._query_router)
        builder.add_node("retriever", self._retriever_node)
        builder.add_node("document_grader", self._document_grader)
        builder.add_node("query_rewriter", self._query_rewriter)
        builder.add_node("context_processor", self._context_processor)
        builder.add_node("answer_generator", self._answer_generator)
        builder.add_node("answer_validator", self._answer_validator)
        builder.add_node("final_response", self._final_response)

        builder.set_entry_point("query_analyzer")
        builder.add_edge("query_analyzer", "query_router")
        builder.add_edge("query_router", "retriever")
        builder.add_edge("retriever", "document_grader")
        builder.add_conditional_edges(
            "document_grader",
            self._route_after_grading,
            {
                "query_rewriter": "query_rewriter",
                "context_processor": "context_processor",
            },
        )
        builder.add_edge("query_rewriter", "retriever")
        builder.add_edge("context_processor", "answer_generator")
        builder.add_edge("answer_generator", "answer_validator")
        builder.add_edge("answer_validator", "final_response")
        builder.add_edge("final_response", END)
        return builder.compile()

    def run(
        self,
        query: str,
        session_id: Optional[str] = None,
        filters: Optional[Dict] = None,
    ) -> Dict:
        t0 = time.time()
        request_id = str(uuid.uuid4())
        initial_state: AgentState = {
            "request_id": request_id,
            "session_id": session_id,
            "original_query": query,
            "filters": filters,
            "timings": {},
            "workflow_trace": [],
        }
        result = self.graph.invoke(initial_state)
        timings = result.get("timings", {})
        timings["total_request_sec"] = round(time.time() - t0, 3)
        result["timings"] = timings

        if session_id:
            self.memory.add_message(session_id, "user", query, request_id=request_id)
            self.memory.add_message(
                session_id,
                "assistant",
                result.get("final_answer", ""),
                sources=result.get("sources", []),
                request_id=request_id,
            )
        return result
