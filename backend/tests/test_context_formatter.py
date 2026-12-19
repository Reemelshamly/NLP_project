
import pytest

from backend.app.generation.context_formatter import (
    format_context,
    format_citation,
    extract_source_metadata,
)


def test_format_context_with_pdf():
    chunks = [
        {
            "id": "chunk_1",
            "text": "Natural Language Processing is a field of AI.",
            "metadata": {
                "document_name": "NLP.pdf",
                "page_number": 3,
            },
        }
    ]

    result = format_context(chunks)

    assert "[Source 1: NLP.pdf, Page 3]" in result
    assert "Natural Language Processing" in result


def test_format_context_with_pptx():
    chunks = [
        {
            "id": "chunk_1",
            "text": "Introduction to machine learning.",
            "metadata": {
                "document_name": "ML.pptx",
                "slide_number": 5,
            },
        }
    ]

    result = format_context(chunks)

    assert "[Source 1: ML.pptx, Slide 5]" in result


def test_format_context_with_txt():
    chunks = [
        {
            "id": "chunk_1",
            "text": "This is a text document.",
            "metadata": {
                "document_name": "notes.txt",
                "source": "notes.txt",
            },
        }
    ]

    result = format_context(chunks)

    assert "[Source 1: notes.txt]" in result
    assert "This is a text document." in result


def test_format_multiple_chunks():
    chunks = [
        {
            "id": "1",
            "text": "First document content.",
            "metadata": {"document_name": "A.pdf"},
        },
        {
            "id": "2",
            "text": "Second document content.",
            "metadata": {"document_name": "B.pdf"},
        },
    ]

    result = format_context(chunks)

    assert "[Source 1: A.pdf]" in result
    assert "[Source 2: B.pdf]" in result


def test_format_multiple_chunks_same_document():
    chunks = [
        {
            "id": "1",
            "text": "First page content.",
            "metadata": {
                "document_name": "A.pdf",
                "page_number": 1,
            },
        },
        {
            "id": "2",
            "text": "Second page content.",
            "metadata": {
                "document_name": "A.pdf",
                "page_number": 2,
            },
        },
    ]

    result = format_context(chunks)

    assert "[Source 1: A.pdf, Page 1]" in result
    assert "[Source 2: A.pdf, Page 2]" in result


def test_empty_chunks():
    assert format_context([]) == (
        "No relevant document context was found."
    )


def test_missing_metadata():
    chunks = [
        {
            "id": "1",
            "text": "Some content.",
            "metadata": {},
        }
    ]

    result = format_context(chunks)

    assert "Unknown source" in result


def test_missing_metadata_field():
    chunks = [
        {
            "id": "1",
            "text": "Some content.",
        }
    ]

    result = format_context(chunks)

    assert "Unknown source" in result


def test_source_fallback():
    chunks = [
        {
            "id": "1",
            "text": "Some content.",
            "metadata": {"source": "source.pdf"},
        }
    ]

    result = format_context(chunks)

    assert "source.pdf" in result


def test_document_id_fallback():
    chunks = [
        {
            "id": "1",
            "text": "Some content.",
            "metadata": {"document_id": "doc-123"},
        }
    ]

    result = format_context(chunks)

    assert "doc-123" in result


def test_extract_source_metadata():
    chunk = {
        "id": "1",
        "text": "Content",
        "metadata": {
            "document_name": "example.pdf",
            "page_number": 4,
            "document_id": "doc-1",
        },
    }

    result = extract_source_metadata(chunk)

    assert result["document_name"] == "example.pdf"
    assert result["page_number"] == 4
    assert result["document_id"] == "doc-1"


def test_format_citation():
    chunk = {
        "text": "Content",
        "metadata": {
            "document_name": "example.pdf",
            "page_number": 2,
        },
    }

    assert format_citation(chunk, 1) == (
        "[Source 1: example.pdf, Page 2]"
    )


def test_format_citation_slide():
    chunk = {
        "text": "Content",
        "metadata": {
            "document_name": "presentation.pptx",
            "slide_number": 7,
        },
    }

    assert format_citation(chunk, 2) == (
        "[Source 2: presentation.pptx, Slide 7]"
    )


def test_page_number_takes_precedence_over_slide_number():
    chunk = {
        "text": "Content",
        "metadata": {
            "document_name": "example.pdf",
            "page_number": 2,
            "slide_number": 7,
        },
    }

    result = format_citation(chunk)

    assert "Page 2" in result
    assert "Slide 7" not in result


def test_invalid_chunks_type():
    with pytest.raises(TypeError):
        format_context("invalid")


def test_invalid_chunk():
    with pytest.raises(TypeError):
        format_context(["invalid"])


def test_empty_chunk_text():
    with pytest.raises(ValueError):
        format_context([
            {
                "text": " ",
                "metadata": {},
            }
        ])


def test_non_string_chunk_text():
    with pytest.raises(ValueError):
        format_context([
            {
                "text": 123,
                "metadata": {},
            }
        ])


def test_invalid_metadata_type():
    with pytest.raises(TypeError):
        format_context([
            {
                "text": "Content",
                "metadata": "invalid",
            }
        ])


@pytest.mark.parametrize("number", [0, -1, 1.5, True, None])
def test_invalid_source_number(number):
    with pytest.raises(ValueError):
        format_citation(
            {"text": "Content", "metadata": {}},
            number,
        )


def test_whitespace_is_stripped_from_content():
    result = format_context([
        {
            "text": "  Hello World  ",
            "metadata": {},
        }
    ])

    assert "Hello World" in result
    assert "  Hello World  " not in result
