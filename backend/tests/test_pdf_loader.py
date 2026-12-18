
from pathlib import Path
from pypdf import PdfWriter

import pytest

from backend.app.ingestion.pdf_loader import extract_pdf_text


def test_extract_pdf_text(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)

    with open(pdf_path, "wb") as file:
        writer.write(file)

    result = extract_pdf_text(str(pdf_path))

    assert len(result) == 1
    assert result[0]["page_number"] == 1
    assert result[0]["text"] == ""


def test_missing_pdf():
    with pytest.raises(FileNotFoundError):
        extract_pdf_text("missing.pdf")


def test_invalid_file_type(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello")

    with pytest.raises(ValueError):
        extract_pdf_text(str(file_path))
