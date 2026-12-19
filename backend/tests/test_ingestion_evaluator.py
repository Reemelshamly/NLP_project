
import pytest

from backend.app.evaluation.ingestion_evaluator import evaluate_ingestion


def test_evaluate_pdf_extraction():
    pages = [
        {"page_number": 1, "text": "Natural language processing"},
        {"page_number": 2, "text": "Machine learning"}
    ]

    result = evaluate_ingestion(
        pages,
        expected_text="Natural language processing Machine learning",
        location_key="page_number"
    )

    assert result["total_items"] == 2
    assert result["non_empty_items"] == 2
    assert result["empty_items"] == 0
    assert result["extraction_completeness"] == 1.0
    assert result["location_preserved"] is True


def test_evaluate_pptx_extraction():
    slides = [
        {"slide_number": 1, "text": "Introduction"},
        {"slide_number": 2, "text": "Conclusion"}
    ]

    result = evaluate_ingestion(
        slides,
        expected_text="Introduction Conclusion",
        location_key="slide_number"
    )

    assert result["total_items"] == 2
    assert result["extraction_completeness"] == 1.0
    assert result["location_preserved"] is True


def test_evaluate_txt_extraction():
    content = {"text": "This is a sample document."}

    result = evaluate_ingestion(
        content,
        expected_text="This is a sample document."
    )

    assert result["total_items"] == 1
    assert result["non_empty_items"] == 1
    assert result["extraction_completeness"] == 1.0
    assert result["empty_extraction"] is False


def test_empty_extraction():
    result = evaluate_ingestion([])

    assert result["total_items"] == 0
    assert result["non_empty_items"] == 0
    assert result["empty_items"] == 0
    assert result["empty_extraction"] is True


def test_empty_page_is_detected():
    pages = [
        {"page_number": 1, "text": "Some content"},
        {"page_number": 2, "text": ""}
    ]

    result = evaluate_ingestion(
        pages,
        location_key="page_number"
    )

    assert result["empty_items"] == 1
    assert result["non_empty_items"] == 1
    assert result["location_preserved"] is True


def test_metadata_preservation():
    metadata = {
        "document_id": "doc-123",
        "document_name": "sample.pdf",
        "file_type": "pdf"
    }

    pages = [
        {
            "page_number": 1,
            "text": "First page",
            **metadata
        },
        {
            "page_number": 2,
            "text": "Second page",
            **metadata
        }
    ]

    result = evaluate_ingestion(
        pages,
        document_metadata=metadata,
        location_key="page_number"
    )

    assert result["metadata_preserved"] is True


def test_metadata_missing_from_item():
    metadata = {"document_id": "doc-123"}

    pages = [
        {"page_number": 1, "text": "First page"},
        {"page_number": 2, "text": "Second page", **metadata}
    ]

    result = evaluate_ingestion(
        pages,
        document_metadata=metadata
    )

    assert result["metadata_preserved"] is False


def test_invalid_extracted_content():
    with pytest.raises(TypeError):
        evaluate_ingestion("invalid")


def test_invalid_expected_text():
    with pytest.raises(TypeError):
        evaluate_ingestion([], expected_text=123)


def test_processing_time_is_returned():
    result = evaluate_ingestion(
        [],
        processing_time_seconds=1.25
    )

    assert result["processing_time_seconds"] == 1.25
