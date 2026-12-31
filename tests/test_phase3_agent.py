from database.session import init_db
from memory.conversation_memory import ConversationMemory
from agent.graph import DocuRAGAgent


class _MockRetriever:
    def retrieve(self, query: str, filters=None, strategy=None, top_k=8):
        return {
            "chunks": [
                {
                    "id": "doc1_p_0",
                    "text": "DocuRAG 2.0 uses LangGraph for agentic RAG orchestration.",
                    "metadata": {
                        "document_id": "doc1",
                        "document_name": "architecture.pdf",
                        "page_number": 1,
                        "section_title": "Overview",
                    },
                    "rerank_score": 0.95,
                    "rrf_score": 0.032,
                }
            ],
            "timings": {"retrieval_sec": 0.01, "reranking_sec": 0.005},
            "strategy": strategy or "standard_hybrid",
        }


def test_conversation_memory_isolation():
    init_db()
    mem = ConversationMemory()
    mem.clear_session("sess_a")
    mem.clear_session("sess_b")

    mem.add_message("sess_a", "user", "Hello A")
    mem.add_message("sess_b", "user", "Hello B")

    hist_a = mem.get_history("sess_a")
    hist_b = mem.get_history("sess_b")
    assert len(hist_a) == 1 and hist_a[0]["content"] == "Hello A"
    assert len(hist_b) == 1 and hist_b[0]["content"] == "Hello B"

    mem.clear_session("sess_a")
    mem.clear_session("sess_b")


def test_langgraph_agent_workflow():
    init_db()
    mem = ConversationMemory()
    mem.clear_session("sess_agent")

    agent = DocuRAGAgent(retriever=_MockRetriever(), memory=mem)
    res = agent.run("What does DocuRAG 2.0 use?", session_id="sess_agent")

    assert "final_answer" in res
    assert len(res["sources"]) == 1
    assert res["sources"][0]["filename"] == "architecture.pdf"
    assert "query_analyzer" in res["workflow_trace"]
    assert "final_response" in res["workflow_trace"]
    assert len(mem.get_history("sess_agent")) == 2

    mem.clear_session("sess_agent")
