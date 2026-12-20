"""Ingest uploaded documents into a notebook's persistent vector collection."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.embeddings.embedding_model import EmbeddingModel
from backend.app.ingestion.metadata_manager import (
    attach_metadata,
    extract_document_metadata,
)
from backend.app.ingestion.pdf_loader import extract_pdf_text
from backend.app.ingestion.pptx_loader import extract_pptx_text
from backend.app.ingestion.text_cleaner import normalize_text
from backend.app.ingestion.txt_loader import extract_txt_text
from backend.app.vectorstore.chroma_store import ChromaStore


def ingest_uploaded_document(
    file_name: str,
    file_content: bytes,
    notebook_id: str,
    vector_store: ChromaStore,
    embedding_model: EmbeddingModel,
    chunk_size: int = 500,
    overlap: int = 50,
) -> Dict[str, Any]:
    """Extract, chunk, embed, and store an uploaded PDF, PPTX, or TXT file."""
    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError("file_name must be a non-empty string")
    if not isinstance(file_content, bytes) or not file_content:
        raise ValueError("file_content must be non-empty bytes")
    if not isinstance(notebook_id, str) or not notebook_id.strip():
        raise ValueError("notebook_id must be a non-empty string")
    if vector_store is None or embedding_model is None:
        raise ValueError("vector_store and embedding_model are required")

    safe_file_name = Path(file_name.replace("\\", "/")).name
    suffix = Path(safe_file_name).suffix.lower()
    if suffix not in {".pdf", ".pptx", ".txt"}:
        raise ValueError("Only PDF, PPTX, and TXT files are supported")

    with TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory) / safe_file_name
        temporary_path.write_bytes(file_content)

        if suffix == ".pdf":
            segments = extract_pdf_text(str(temporary_path))
            location_key = "page_number"
        elif suffix == ".pptx":
            segments = extract_pptx_text(str(temporary_path))
            location_key = "slide_number"
        else:
            segments = [extract_txt_text(str(temporary_path))]
            location_key = None

        document_metadata = extract_document_metadata(str(temporary_path))
        document_metadata["document_name"] = safe_file_name
        document_metadata["source"] = safe_file_name
        # The temporary upload is deleted after ingestion, so do not persist
        # its temporary path in Chroma metadata.
        document_metadata.pop("file_path")

    if location_key:
        segments = attach_metadata(segments, document_metadata, location_key)
    else:
        segments = [
            {**segment, **document_metadata}
            for segment in segments
        ]

    chunks: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for segment in segments:
        text = normalize_text(segment["text"])
        if not text:
            continue

        for chunk in splitter.split_text(text):
            chunk_metadata = {
                key: value
                for key, value in segment.items()
                if key != "text"
            }
            chunk_metadata["chunk_index"] = len(chunks)
            chunks.append(chunk)
            metadatas.append(chunk_metadata)

    if not chunks:
        raise ValueError(f"No extractable text found in {safe_file_name}")

    embeddings = embedding_model.generate_embeddings(chunks)

    try:
        vector_store.get_notebook(notebook_id)
    except ValueError:
        vector_store.create_notebook(notebook_id)

    document_id = document_metadata["document_id"]
    chunk_ids = vector_store.add_notebook_chunks(
        notebook_id=notebook_id,
        document_id=document_id,
        chunks=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "document_id": document_id,
        "file_name": safe_file_name,
        "chunk_count": len(chunk_ids),
        "chunk_ids": chunk_ids,
    }
