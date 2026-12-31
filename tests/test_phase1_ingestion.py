import tempfile
from pathlib import Path
from docx import Document as DocxDocument
from ingestion.pdf_loader import chunking
from database.session import init_db, get_db
from database.models import Document


def test_txt_ingestion_and_parent_child_chunking(tmp_path: Path):
    sample = tmp_path / "sample.txt"
    sample.write_text("Introduction\n\nThis is a test document for DocuRAG 2.0. " * 30, encoding="utf-8")

    res = chunking(str(sample))
    assert res["file_type"] == "txt"
    assert res["page_count"] == 1
    assert len(res["parents"]) >= 1
    assert len(res["children"]) >= len(res["parents"])
    first_child = res["children"][0]
    assert first_child["chunk_type"] == "child"
    assert first_child["page_number"] == 1
    assert first_child["parent_id"].startswith(res["document_id"])


def test_docx_ingestion(tmp_path: Path):
    docx_path = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_heading("Architecture Overview", level=1)
    doc.add_paragraph("DocuRAG 2.0 uses hybrid retrieval and LangGraph orchestration.")
    doc.save(str(docx_path))

    res = chunking(str(docx_path))
    assert res["file_type"] == "docx"
    assert len(res["parents"]) == 1
    assert len(res["children"]) == 1
    assert "LangGraph" in res["children"][0]["text"]


def test_database_init_and_document_crud():
    init_db()
    with get_db() as db:
        doc = Document(
            id="test_doc_001",
            filename="test.txt",
            file_path="/tmp/test.txt",
            file_hash="abc123hash",
            file_type="txt",
            page_count=1,
            chunk_count=2,
            status="indexed",
        )
        db.merge(doc)

    with get_db() as db:
        fetched = db.query(Document).filter(Document.id == "test_doc_001").first()
        assert fetched is not None
        assert fetched.filename == "test.txt"
        db.delete(fetched)
