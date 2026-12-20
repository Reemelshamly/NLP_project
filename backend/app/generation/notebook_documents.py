"""Read and order indexed notebook content for knowledge-generation features."""

import re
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
    stored = collection.get(
        where={"document_name": {"$in": list(selected_names)}},
        include=["documents", "metadatas"],
    )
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


def load_notebook_document_summaries(
    vector_store: ChromaStore,
    notebook_id: str,
    document_names: List[str],
    max_words: int = 120,
) -> List[str]:
    """Build short extractive summaries from the selected indexed documents."""
    if not isinstance(max_words, int) or isinstance(max_words, bool) or max_words <= 0:
        raise ValueError("max_words must be a positive integer")

    documents = load_notebook_documents(
        vector_store=vector_store,
        notebook_id=notebook_id,
        document_names=document_names,
    )
    missing_names = [name for name in document_names if name not in documents]
    if missing_names:
        raise ValueError(
            "No indexed text found for selected document(s): "
            + ", ".join(missing_names)
        )

    summaries = []
    for name in document_names:
        normalized_text = " ".join(documents[name].split())
        sentences = re.split(r"(?<=[.!?])\s+", normalized_text)
        excerpt = " ".join(sentences[:5])
        words = excerpt.split()
        if len(words) > max_words:
            excerpt = " ".join(words[:max_words]) + "..."
        summaries.append(f"{name}: {excerpt}")

    return summaries
