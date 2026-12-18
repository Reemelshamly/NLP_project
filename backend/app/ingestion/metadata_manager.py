
from pathlib import Path
from uuid import uuid4


def extract_document_metadata(file_path: str) -> dict:
    """
    Extract basic metadata from a document file.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    supported_formats = {".pdf", ".pptx", ".txt"}

    if path.suffix.lower() not in supported_formats:
        raise ValueError("Unsupported document format.")

    return {
        "document_id": str(uuid4()),
        "document_name": path.name,
        "file_type": path.suffix.lower().replace(".", ""),
        "file_path": str(path.resolve()),
        "source": path.name
    }


def attach_metadata(
    extracted_content: list[dict],
    document_metadata: dict,
    location_key: str
) -> list[dict]:
    """
    Attach document metadata to each extracted page or slide.
    """

    enriched_content = []

    for item in extracted_content:
        enriched_item = {
            **item,
            **document_metadata
        }

        if location_key not in item:
            raise ValueError(
                f"Missing location field: {location_key}"
            )

        enriched_content.append(enriched_item)

    return enriched_content
