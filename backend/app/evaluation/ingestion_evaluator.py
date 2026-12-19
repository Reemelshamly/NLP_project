import re
import time


def _normalize_for_comparison(text: str) -> str:
    """Normalize whitespace for text comparison."""
    return re.sub(r"\s+", " ", text).strip()


def evaluate_ingestion(
    extracted_content,
    expected_text: str = None,
    document_metadata: dict = None,
    location_key: str = None,
    processing_time_seconds: float = None
) -> dict:
    """
    Evaluate document ingestion quality.

    extracted_content:
        PDF/PPTX: list of page/slide dictionaries.
        TXT: dictionary containing a 'text' field.

    expected_text:
        Optional reference text used to calculate extraction completeness.

    document_metadata:
        Optional metadata dictionary expected on extracted items.

    location_key:
        Optional page_number or slide_number field.

    processing_time_seconds:
        Optional measured extraction duration.
    """
    start_time = time.perf_counter()

    if not isinstance(extracted_content, (list, dict)):
        raise TypeError("extracted_content must be a list or dictionary")

    if expected_text is not None and not isinstance(expected_text, str):
        raise TypeError("expected_text must be a string")

    if document_metadata is not None and not isinstance(document_metadata, dict):
        raise TypeError("document_metadata must be a dictionary")

    if location_key is not None and not isinstance(location_key, str):
        raise TypeError("location_key must be a string")

    if isinstance(extracted_content, dict):
        items = [extracted_content]
        extracted_text = extracted_content.get("text", "")
    else:
        items = extracted_content
        extracted_text = " ".join(
            item.get("text", "")
            for item in items
            if isinstance(item, dict)
        )

    if not all(isinstance(item, dict) for item in items):
        raise TypeError("Every extracted content item must be a dictionary")

    if not all(isinstance(item.get("text", ""), str) for item in items):
        raise TypeError("Every extracted text field must be a string")

    extracted_text = _normalize_for_comparison(extracted_text)

    non_empty_items = sum(
        bool(_normalize_for_comparison(item.get("text", "")))
        for item in items
    )

    total_items = len(items)

    completeness = None
    if expected_text is not None:
        expected = _normalize_for_comparison(expected_text)
        if not expected:
            completeness = 1.0 if not extracted_text else 0.0
        else:
            expected_words = expected.split()
            extracted_words = extracted_text.split()

            matched = sum(
                1 for word in expected_words
                if word in extracted_words
            )
            completeness = round(matched / len(expected_words), 4)

    location_preserved = None
    if location_key is not None:
        location_preserved = all(
            location_key in item for item in items
        )

    metadata_preserved = None
    if document_metadata is not None:
        metadata_preserved = all(
            all(item.get(key) == value for key, value in document_metadata.items())
            for item in items
        )

    elapsed = time.perf_counter() - start_time

    return {
        "total_items": total_items,
        "non_empty_items": non_empty_items,
        "empty_items": total_items - non_empty_items,
        "empty_extraction": not bool(extracted_text),
        "extracted_character_count": len(extracted_text),
        "extraction_completeness": completeness,
        "location_preserved": location_preserved,
        "metadata_preserved": metadata_preserved,
        "processing_time_seconds": (
            processing_time_seconds
            if processing_time_seconds is not None
            else round(elapsed, 6)
        )
    }
