from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for DocuRAG 2.0."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "DocuRAG 2.0"
    APP_VERSION: str = "2.0.0"
    LOG_LEVEL: str = "INFO"

    # LLM Configuration (Groq primary, OpenAI optional fallback)
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "openai/gpt-oss-20b"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-4o-mini"

    # Embedding & Reranking
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage Paths
    UPLOAD_DIR: Path = Path("uploads")
    CHROMA_PATH: Path = Path("./chroma_db")
    COLLECTION_NAME: str = "documents"
    BM25_INDEX_PATH: Path = Path("data/bm25_index.pkl")

    # Relational Database (PostgreSQL in Docker/prod, SQLite fallback for local dev/tests)
    DATABASE_URL: str = "sqlite:///./data/docurag.db"

    # Chunking Defaults
    PARENT_CHUNK_SIZE: int = 1500
    PARENT_CHUNK_OVERLAP: int = 200
    CHILD_CHUNK_SIZE: int = 400
    CHILD_CHUNK_OVERLAP: int = 50


settings = Settings()
