from datetime import datetime, timezone
from sqlalchemy import Column, String, Integer, Float, DateTime, Text, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Document(Base):
    __tablename__ = "documents"

    id = Column(String(64), primary_key=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)
    file_hash = Column(String(64), unique=True, nullable=False, index=True)
    file_type = Column(String(32), nullable=False)
    page_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    status = Column(String(32), default="pending")  # pending | processing | indexed | failed
    error_message = Column(Text, nullable=True)
    metadata_json = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(64), primary_key=True)
    title = Column(String(255), default="New Conversation")
    created_at = Column(DateTime(timezone=True), default=utcnow)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"

    id = Column(String(64), primary_key=True)
    conversation_id = Column(String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(32), nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    sources_json = Column(JSON, default=list)
    request_id = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    conversation = relationship("Conversation", back_populates="messages")


class RetrievalTrace(Base):
    __tablename__ = "retrieval_traces"

    request_id = Column(String(64), primary_key=True)
    session_id = Column(String(64), nullable=True, index=True)
    original_query = Column(Text, nullable=False)
    rewritten_queries = Column(JSON, default=list)
    strategy_selected = Column(String(64), nullable=True)
    retry_count = Column(Integer, default=0)
    timings_json = Column(JSON, default=dict)
    retrieved_chunks_json = Column(JSON, default=list)
    validation_json = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id = Column(String(64), primary_key=True)
    experiment_name = Column(String(128), nullable=False)
    config_json = Column(JSON, default=dict)
    metrics_json = Column(JSON, default=dict)
    dataset_version = Column(String(64), default="v1")
    created_at = Column(DateTime(timezone=True), default=utcnow)
