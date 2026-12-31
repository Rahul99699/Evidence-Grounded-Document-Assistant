import hashlib
import re
from pathlib import Path
from typing import Dict, List
import pymupdf as fitz
from docx import Document as DocxDocument


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def compute_file_hash(path: str | Path) -> str:
    """Compute SHA-256 hash of a file for duplicate detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def generate_document_id(path: str | Path, file_hash: str | None = None) -> str:
    """Generate a stable 16-char document ID."""
    seed = file_hash or str(Path(path).resolve())
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = text.replace("\xa0", " ").replace("\t", " ")
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def _detect_section_title(text: str) -> str:
    """Heuristic: first short non-empty line that looks like a heading."""
    for line in text.splitlines()[:5]:
        s = line.strip()
        if 3 <= len(s) <= 80 and not s.endswith((".", ",", ";")):
            return s
    return "General"


def load_document(path: str | Path) -> Dict:
    """
    Load PDF, DOCX, or TXT into page-level structured records.
    Returns:
        {
            "document_id": str,
            "document_name": str,
            "file_hash": str,
            "file_type": str,
            "page_count": int,
            "pages": [{"page_number": int, "text": str, "section_title": str}]
        }
    """
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    file_hash = compute_file_hash(file_path)
    document_id = generate_document_id(file_path, file_hash)
    pages: List[Dict] = []

    if ext == ".pdf":
        with fitz.open(str(file_path)) as doc:
            page_count = doc.page_count
            for page_num, page in enumerate(doc, start=1):
                text = clean_text(page.get_text("text"))
                if text:
                    pages.append({
                        "page_number": page_num,
                        "text": text,
                        "section_title": _detect_section_title(text),
                    })
    elif ext == ".docx":
        doc = DocxDocument(str(file_path))
        paragraphs = [clean_text(p.text) for p in doc.paragraphs if clean_text(p.text)]
        full_text = "\n\n".join(paragraphs)
        page_count = 1
        if full_text:
            pages.append({
                "page_number": 1,
                "text": full_text,
                "section_title": _detect_section_title(full_text),
            })
    else:  # .txt
        raw = file_path.read_text(encoding="utf-8", errors="ignore")
        text = clean_text(raw)
        page_count = 1
        if text:
            pages.append({
                "page_number": 1,
                "text": text,
                "section_title": _detect_section_title(text),
            })

    return {
        "document_id": document_id,
        "document_name": file_path.name,
        "file_hash": file_hash,
        "file_type": ext.lstrip("."),
        "page_count": page_count,
        "pages": pages,
    }
