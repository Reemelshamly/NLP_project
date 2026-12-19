
"""Format retrieved document chunks and generate source citations."""

from typing import Any, Dict, List


def extract_source_metadata(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Extract document name, source, and page/slide information."""

    if not isinstance(chunk, dict):
        raise TypeError("chunk must be a dictionary")

    metadata = chunk.get("metadata") or {}

    if not isinstance(metadata, dict):
        raise TypeError("chunk metadata must be a dictionary")

    document_name = (
        metadata.get("document_name")
        or metadata.get("source")
        or metadata.get("document_id")
        or "Unknown source"
    )

    return {
        "document_name": str(document_name),
        "source": metadata.get("source"),
        "document_id": metadata.get("document_id"),
        "page_number": metadata.get("page_number"),
        "slide_number": metadata.get("slide_number"),
    }


def format_citation(
    chunk: Dict[str, Any],
    source_number: int = 1
) -> str:
    """Generate a readable citation for a retrieved chunk."""

    if not isinstance(chunk, dict):
        raise TypeError("chunk must be a dictionary")

    if (
        not isinstance(source_number, int)
        or isinstance(source_number, bool)
        or source_number <= 0
    ):
        raise ValueError("source_number must be a positive integer")

    source = extract_source_metadata(chunk)

    citation = f"[Source {source_number}: {source['document_name']}"

    if source["page_number"] is not None:
        citation += f", Page {source['page_number']}"
    elif source["slide_number"] is not None:
        citation += f", Slide {source['slide_number']}"

    citation += "]"

    return citation


def format_context(chunks: List[Dict[str, Any]]) -> str:
    """
    Format retrieved chunks into readable context with citations.

    Compatible with dense and hybrid retrieval results.
    """

    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list")

    if not chunks:
        return "No relevant document context was found."

    formatted_chunks = []

    for index, chunk in enumerate(chunks, start=1):

        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary")

        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each chunk must contain non-empty text")

        citation = format_citation(chunk, index)

        formatted_chunk = (
            f"{citation}\n"
            f"Content:\n"
            f"{text.strip()}"
        )

        formatted_chunks.append(formatted_chunk)

    return "\n\n".join(formatted_chunks)
