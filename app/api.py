import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.graph import DocuRAGAgent
from core.config import settings
from database.models import Document, EvaluationRun, RetrievalTrace
from database.session import get_db, init_db
from ingestion.document_loader import SUPPORTED_EXTENSIONS, compute_file_hash, generate_document_id, load_document
from ingestion.pdf_loader import chunking
from memory.conversation_memory import ConversationMemory
from reranking.cross_encoder import Reranker
from retrieval.bm25_store import BM25Store
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.vector_store import VectorStore

app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if Path("static").exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")

settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
init_db()

GLOBAL_VECTOR_STORE: Optional[VectorStore] = None
GLOBAL_BM25_STORE: Optional[BM25Store] = None
GLOBAL_RERANKER: Optional[Reranker] = None


def get_vector_store() -> VectorStore:
    global GLOBAL_VECTOR_STORE
    if GLOBAL_VECTOR_STORE is None:
        GLOBAL_VECTOR_STORE = VectorStore()
    return GLOBAL_VECTOR_STORE


def get_bm25_store() -> BM25Store:
    global GLOBAL_BM25_STORE
    if GLOBAL_BM25_STORE is None:
        GLOBAL_BM25_STORE = BM25Store()
    return GLOBAL_BM25_STORE


def get_reranker() -> Reranker:
    global GLOBAL_RERANKER
    if GLOBAL_RERANKER is None:
        GLOBAL_RERANKER = Reranker(model_name=settings.RERANKER_MODEL)
    return GLOBAL_RERANKER


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    document_ids: Optional[List[str]] = None


class EvalRunRequest(BaseModel):
    experiment_name: str = "docurag_v2_benchmark"
    dataset_version: str = "v1"


def _index_document_background(doc_id: str, file_path: str) -> None:
    try:
        with get_db() as db:
            doc = db.query(Document).filter(Document.id == doc_id).first()
            if doc:
                doc.status = "processing"

        chunks_dict = chunking(file_path)
        parents = chunks_dict["parents"]
        children = chunks_dict["children"]
        all_chunks = parents + children

        for c in all_chunks:
            c["page"] = c.get("page_number", 0)

        get_vector_store().add_chunks(all_chunks)
        get_bm25_store().add_chunks(children)

        with get_db() as db:
            doc = db.query(Document).filter(Document.id == doc_id).first()
            if doc:
                doc.status = "indexed"
                doc.page_count = chunks_dict.get("page_count", 0)
                doc.chunk_count = len(all_chunks)
    except Exception as exc:
        with get_db() as db:
            doc = db.query(Document).filter(Document.id == doc_id).first()
            if doc:
                doc.status = "failed"
                doc.error_message = str(exc)


@app.get("/", response_class=HTMLResponse)
async def read_root():
    index_path = Path("static/index.html")
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<h1>DocuRAG 2.0 API</h1>"


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "app": settings.APP_NAME, "version": settings.APP_VERSION}


@app.post("/api/documents/upload")
@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    file_path = settings.UPLOAD_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    file_hash = compute_file_hash(file_path)
    doc_id = generate_document_id(file_path, file_hash)

    with get_db() as db:
        existing = db.query(Document).filter(Document.file_hash == file_hash).first()
        if existing:
            return {
                "document_id": existing.id,
                "filename": existing.filename,
                "status": existing.status,
                "duplicate": True,
                "message": "Duplicate document detected; returning existing record.",
            }
        db.add(
            Document(
                id=doc_id,
                filename=file.filename,
                file_path=str(file_path),
                file_hash=file_hash,
                file_type=ext.lstrip("."),
                status="pending",
            )
        )

    background_tasks.add_task(_index_document_background, doc_id, str(file_path))
    return {
        "document_id": doc_id,
        "filename": file.filename,
        "status": "pending",
        "duplicate": False,
        "message": "File uploaded successfully. Indexing started in background.",
    }


@app.get("/api/documents")
async def list_documents():
    with get_db() as db:
        docs = db.query(Document).order_by(Document.created_at.desc()).all()
        return [
            {
                "id": d.id,
                "filename": d.filename,
                "file_type": d.file_type,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
                "status": d.status,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in docs
        ]


@app.get("/api/documents/{document_id}")
async def get_document(document_id: str):
    with get_db() as db:
        d = db.query(Document).filter(Document.id == document_id).first()
        if not d:
            raise HTTPException(status_code=404, detail="Document not found")
        return {
            "id": d.id,
            "filename": d.filename,
            "file_type": d.file_type,
            "page_count": d.page_count,
            "chunk_count": d.chunk_count,
            "status": d.status,
            "error_message": d.error_message,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    with get_db() as db:
        d = db.query(Document).filter(Document.id == document_id).first()
        if not d:
            raise HTTPException(status_code=404, detail="Document not found")
        db.delete(d)

    get_bm25_store().delete_document(document_id)
    try:
        get_vector_store().collection.delete(where={"document_id": document_id})
    except Exception:
        pass
    return {"deleted": True, "document_id": document_id}


@app.post("/api/documents/{document_id}/reindex")
async def reindex_document(document_id: str, background_tasks: BackgroundTasks = BackgroundTasks()):
    with get_db() as db:
        d = db.query(Document).filter(Document.id == document_id).first()
        if not d:
            raise HTTPException(status_code=404, detail="Document not found")
        file_path = d.file_path
        d.status = "pending"

    get_bm25_store().delete_document(document_id)
    try:
        get_vector_store().collection.delete(where={"document_id": document_id})
    except Exception:
        pass
    background_tasks.add_task(_index_document_background, document_id, file_path)
    return {"document_id": document_id, "status": "reindexing"}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    retriever = HybridRetriever(get_vector_store(), get_bm25_store(), get_reranker())
    agent = DocuRAGAgent(retriever=retriever, memory=ConversationMemory())
    filters = {"document_ids": request.document_ids} if request.document_ids else None
    result = agent.run(query=request.query, session_id=request.session_id, filters=filters)

    sources = result.get("sources", [])
    document_ids = {source.get("document_id") for source in sources if source.get("document_id")}
    with get_db() as db:
        documents = db.query(Document).filter(Document.id.in_(document_ids)).all() if document_ids else []
        document_paths = {document.id: document.file_path for document in documents}

    page_cache = {}
    for source in sources:
        document_id = source.get("document_id")
        file_path = document_paths.get(document_id)
        if not file_path or not Path(file_path).exists():
            source["page_text"] = ""
            continue
        try:
            if document_id not in page_cache:
                page_cache[document_id] = {
                    page.get("page_number"): page.get("text", "")
                    for page in load_document(file_path).get("pages", [])
                }
            source["page_text"] = page_cache[document_id].get(source.get("page_number"), "")
        except Exception:
            source["page_text"] = ""

    with get_db() as db:
        db.add(
            RetrievalTrace(
                request_id=result["request_id"],
                session_id=request.session_id,
                original_query=request.query,
                rewritten_queries=result.get("rewritten_queries", []),
                strategy_selected=result.get("strategy"),
                retry_count=result.get("retry_count", 0),
                timings_json=result.get("timings", {}),
                retrieved_chunks_json=sources,
                validation_json=result.get("validation", {}),
            )
        )

    return {
        "request_id": result["request_id"],
        "answer": result.get("final_answer", ""),
        "sources": sources,
        "strategy": result.get("strategy"),
        "validation": result.get("validation", {}),
        "workflow_trace": result.get("workflow_trace", []),
        "timings": result.get("timings", {}),
    }


@app.get("/api/chat/history/{session_id}")
async def get_chat_history(session_id: str):
    return {"session_id": session_id, "messages": ConversationMemory().get_history(session_id)}


@app.delete("/api/chat/history/{session_id}")
async def delete_chat_history(session_id: str):
    cleared = ConversationMemory().clear_session(session_id)
    return {"session_id": session_id, "cleared": cleared}


@app.get("/api/retrieval/trace/{request_id}")
async def get_retrieval_trace(request_id: str):
    with get_db() as db:
        t = db.query(RetrievalTrace).filter(RetrievalTrace.request_id == request_id).first()
        if not t:
            raise HTTPException(status_code=404, detail="Trace not found")
        return {
            "request_id": t.request_id,
            "session_id": t.session_id,
            "original_query": t.original_query,
            "rewritten_queries": t.rewritten_queries,
            "strategy_selected": t.strategy_selected,
            "retry_count": t.retry_count,
            "timings": t.timings_json,
            "sources": t.retrieved_chunks_json,
            "validation": t.validation_json,
        }


@app.get("/api/evaluation/metrics")
async def get_evaluation_metrics():
    with get_db() as db:
        runs = db.query(EvaluationRun).order_by(EvaluationRun.created_at.desc()).all()
        return [
            {
                "id": r.id,
                "experiment_name": r.experiment_name,
                "dataset_version": r.dataset_version,
                "config": r.config_json,
                "metrics": r.metrics_json,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in runs
        ]
