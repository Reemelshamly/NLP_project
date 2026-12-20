"""Read and order indexed notebook content for knowledge-generation features."""

from typing import Dict, List

from backend.app.vectorstore.chroma_store import ChromaStore


def load_notebook_documents(
    vector_store: ChromaStore,
    notebook_id: str,
    document_names: List[str],
) -> Dict[str, str]:
    """Return selected document text by joining each document's ordered chunks."""
    if vector_store is None:
        raise ValueError("vector_store is required")
    if not isinstance(document_names, list) or not document_names:
        raise ValueError("document_names must be a non-empty list")
    if not all(isinstance(name, str) and name.strip() for name in document_names):
        raise ValueError("document_names must contain non-empty strings")

    selected_names = set(document_names)
    collection = vector_store.get_notebook(notebook_id)
    stored = collection.get(include=["documents", "metadatas"])
    grouped: Dict[str, List[tuple[int, int, str]]] = {
        name: [] for name in document_names
    }

    for position, (text, metadata) in enumerate(
        zip(stored["documents"], stored["metadatas"])
    ):
        if not isinstance(text, str) or not text.strip() or not metadata:
            continue

        source_name = (
            metadata.get("document_name")
            or metadata.get("source")
        )
        if source_name not in selected_names:
            continue

        page_number = metadata.get(
            "page_number",
            metadata.get("slide_number", 0),
        )
        if not isinstance(page_number, int):
            page_number = 0

        chunk_index = metadata.get("chunk_index", position)
        if not isinstance(chunk_index, int):
            chunk_index = position

        grouped[source_name].append((page_number, chunk_index, text.strip()))

    return {
        name: "\n\n".join(
            text
            for _, _, text in sorted(chunks, key=lambda item: (item[0], item[1]))
        )
        for name, chunks in grouped.items()
        if chunks
    }
