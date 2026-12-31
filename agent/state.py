from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    request_id: str
    session_id: Optional[str]
    original_query: str
    resolved_query: str
    rewritten_queries: List[str]
    filters: Optional[Dict[str, Any]]
    strategy: str
    retrieved_chunks: List[Dict[str, Any]]
    is_sufficient: bool
    retry_count: int
    max_retries: int
    formatted_context: str
    sources: List[Dict[str, Any]]
    draft_answer: str
    validation: Dict[str, Any]
    final_answer: str
    timings: Dict[str, Any]
    workflow_trace: List[str]
