from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.config import settings

SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


class BaseChunker(ABC):
    """Abstract base class for chunking strategies."""

    @abstractmethod
    def chunk(self, doc_data: Dict) -> Dict[str, List[Dict]]:
        """Return {'parents': [...], 'children': [...]}."""
        raise NotImplementedError


class ParentChildChunker(BaseChunker):
    """Two-level parent-child chunker preserving page numbers and section metadata."""

    def __init__(
        self,
        parent_size: int = settings.PARENT_CHUNK_SIZE,
        parent_overlap: int = settings.PARENT_CHUNK_OVERLAP,
        child_size: int = settings.CHILD_CHUNK_SIZE,
        child_overlap: int = settings.CHILD_CHUNK_OVERLAP,
    ):
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size,
            chunk_overlap=parent_overlap,
            separators=SEPARATORS,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_size,
            chunk_overlap=child_overlap,
            separators=SEPARATORS,
        )

    def chunk(self, doc_data: Dict) -> Dict[str, List[Dict]]:
        parents: List[Dict] = []
        children: List[Dict] = []
        doc_id = doc_data["document_id"]
        doc_name = doc_data["document_name"]
        upload_ts = datetime.now(timezone.utc).isoformat()

        parent_idx = 0
        child_idx = 0

        for page in doc_data.get("pages", []):
            page_num = page["page_number"]
            section_title = page.get("section_title", "General")
            for p_text in self.parent_splitter.split_text(page["text"]):
                p_text = p_text.strip()
                if not p_text:
                    continue
                parent_id = f"{doc_id}_p_{parent_idx}"
                parents.append({
                    "chunk_id": parent_id,
                    "parent_id": parent_id,
                    "document_id": doc_id,
                    "document_name": doc_name,
                    "page_number": page_num,
                    "section_title": section_title,
                    "chunk_type": "parent",
                    "upload_timestamp": upload_ts,
                    "text": p_text,
                })
                for c_text in self.child_splitter.split_text(p_text):
                    c_text = c_text.strip()
                    if not c_text:
                        continue
                    child_id = f"{doc_id}_c_{child_idx}"
                    children.append({
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "document_id": doc_id,
                        "document_name": doc_name,
                        "page_number": page_num,
                        "section_title": section_title,
                        "chunk_type": "child",
                        "upload_timestamp": upload_ts,
                        "text": c_text,
                    })
                    child_idx += 1
                parent_idx += 1

        return {"parents": parents, "children": children}
