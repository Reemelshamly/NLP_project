
import pytest

from backend.app.ingestion.metadata_manager import (
    extract_document_metadata,
    attach_metadata
)


def test_extract_pdf_metadata(tmp_path):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"test")

    metadata = extract_document_metadata(str(file_path))

    assert metadata["document_name"] == "sample.pdf"
    assert metadata["file_type"] == "pdf"
    assert metadata["source"] == "sample.pdf"
    assert metadata["document_id"]


def test_extract_pptx_metadata(tmp_path):
    file_path = tmp_path / "presentation.pptx"
    file_path.write_bytes(b"test")

    metadata = extract_document_metadata(str(file_path))

    assert metadata["file_type"] == "pptx"


def test_extract_txt_metadata(tmp_path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text("Hello")

    metadata = extract_document_metadata(str(file_path))

    assert metadata["file_type"] == "txt"


def test_missing_document():
    with pytest.raises(FileNotFoundError):
        extract_document_metadata("missing.pdf")


def test_unsupported_format(tmp_path):
    file_path = tmp_path / "sample.docx"
    file_path.write_text("Hello")

    with pytest.raises(ValueError):
        extract_document_metadata(str(file_path))


def test_attach_pdf_metadata(tmp_path):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"test")

    metadata = extract_document_metadata(str(file_path))

    pages = [
        {"page_number": 1, "text": "First page"},
        {"page_number": 2, "text": "Second page"}
    ]

    result = attach_metadata(pages, metadata, "page_number")

    assert len(result) == 2
    assert result[0]["page_number"] == 1
    assert result[1]["page_number"] == 2
    assert result[0]["document_id"] == metadata["document_id"]
    assert result[1]["document_name"] == "sample.pdf"


def test_attach_pptx_metadata(tmp_path):
    file_path = tmp_path / "slides.pptx"
    file_path.write_bytes(b"test")

    metadata = extract_document_metadata(str(file_path))

    slides = [
        {"slide_number": 1, "text": "Introduction"}
    ]

    result = attach_metadata(slides, metadata, "slide_number")

    assert result[0]["slide_number"] == 1
    assert result[0]["file_type"] == "pptx"


def test_missing_location_field(tmp_path):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"test")

    metadata = extract_document_metadata(str(file_path))

    with pytest.raises(ValueError):
        attach_metadata(
            [{"text": "Some content"}],
            metadata,
            "page_number"
        )
