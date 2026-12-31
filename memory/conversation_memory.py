import uuid
from typing import Dict, List
from database.models import Conversation, Message
from database.session import get_db
from retrieval.query_strategies import _chat_completion


class ConversationMemory:
    """Session-isolated conversational memory backed by relational DB."""

    def get_history(self, session_id: str, limit: int = 10) -> List[Dict]:
        with get_db() as db:
            rows = (
                db.query(Message)
                .filter(Message.conversation_id == session_id)
                .order_by(Message.created_at.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "id": r.id,
                    "role": r.role,
                    "content": r.content,
                    "sources": r.sources_json or [],
                    "request_id": r.request_id,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in reversed(rows)
            ]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: List[Dict] | None = None,
        request_id: str | None = None,
    ) -> None:
        with get_db() as db:
            conv = db.query(Conversation).filter(Conversation.id == session_id).first()
            if not conv:
                conv = Conversation(id=session_id, title=content[:60] if role == "user" else "New Conversation")
                db.add(conv)
            msg = Message(
                id=str(uuid.uuid4()),
                conversation_id=session_id,
                role=role,
                content=content,
                sources_json=sources or [],
                request_id=request_id,
            )
            db.add(msg)

    def clear_session(self, session_id: str) -> bool:
        with get_db() as db:
            conv = db.query(Conversation).filter(Conversation.id == session_id).first()
            if not conv:
                return False
            db.delete(conv)
            return True

    def resolve_contextual_query(self, session_id: str, query: str) -> str:
        """Resolve pronouns/follow-ups using recent conversation turns without polluting retrieval."""
        history = self.get_history(session_id, limit=4)
        if not history:
            return query
        history_text = "\n".join(f"{m['role'].upper()}: {m['content'][:300]}" for m in history)
        resolved = _chat_completion(
            "Rewrite the user's latest question into a standalone search query using the conversation history. "
            "If it is already standalone, return it unchanged. Output ONLY the standalone query.",
            f"History:\n{history_text}\n\nLatest question: {query}",
            temperature=0.0,
        )
        return resolved or query
