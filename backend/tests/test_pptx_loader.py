
import pytest
from pptx import Presentation
from pptx.util import Inches

from backend.app.ingestion.pptx_loader import extract_pptx_text


def test_extract_pptx_text(tmp_path):
    pptx_path = tmp_path / "sample.pptx"

    presentation = Presentation()

    slide = presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )

    textbox = slide.shapes.add_textbox(
        Inches(1), Inches(1), Inches(5), Inches(1)
    )

    textbox.text = "Introduction to NLP"

    presentation.save(str(pptx_path))

    result = extract_pptx_text(str(pptx_path))

    assert len(result) == 1
    assert result[0]["slide_number"] == 1
    assert "Introduction to NLP" in result[0]["text"]


def test_missing_pptx():
    with pytest.raises(FileNotFoundError):
        extract_pptx_text("missing.pptx")


def test_invalid_file_type(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello")

    with pytest.raises(ValueError):
        extract_pptx_text(str(file_path))
