from typing import Dict
from ingestion.document_loader import load_document
from ingestion.chunker import ParentChildChunker


def chunking(path: str) -> Dict:
    """
    Backward-compatible entrypoint for document ingestion.
    Supports PDF, DOCX, and TXT and returns parent-child chunks + metadata.
    """
    doc_data = load_document(path)
    chunker = ParentChildChunker()
    result = chunker.chunk(doc_data)
    result["document_id"] = doc_data["document_id"]
    result["document_name"] = doc_data["document_name"]
    result["file_hash"] = doc_data["file_hash"]
    result["file_type"] = doc_data["file_type"]
    result["page_count"] = doc_data["page_count"]
    return result
