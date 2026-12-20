from io import BytesIO

import numpy as np
import pytest
from pptx import Presentation
from pptx.util import Inches
from pypdf import PdfWriter

from backend.app.ingestion.document_ingestor import ingest_uploaded_document
from backend.app.retrieval.retriever import Retriever
from backend.app.vectorstore import ChromaStore


class FakeEmbeddingModel:
    def generate_embeddings(self, texts, input_type="passage"):
        if input_type not in ("query", "passage"):
            raise ValueError("input_type must be 'query' or 'passage'")
        return np.ones((len(texts), 3), dtype=np.float32)


@pytest.fixture
def dependencies(tmp_path):
    return (
        ChromaStore(persist_directory=str(tmp_path / "chroma")),
        FakeEmbeddingModel(),
    )


def test_ingest_txt_persists_chunks_and_document_metadata(dependencies):
    vector_store, embedding_model = dependencies
    content = b"Contexta indexes text and preserves its source."

    result = ingest_uploaded_document(
        file_name="notes.txt",
        file_content=content,
        notebook_id="research",
        vector_store=vector_store,
        embedding_model=embedding_model,
        chunk_size=24,
        overlap=4,
    )

    stored = vector_store.get_notebook("research").get(
        include=["documents", "metadatas"]
    )
    assert result["chunk_count"] > 1
    assert len(stored["documents"]) == result["chunk_count"]
    assert all(metadata["document_id"] == result["document_id"] for metadata in stored["metadatas"])
    assert all(metadata["document_name"] == "notes.txt" for metadata in stored["metadatas"])
    assert all(metadata["file_type"] == "txt" for metadata in stored["metadatas"])
    assert all("file_path" not in metadata for metadata in stored["metadatas"])
    retrieved = Retriever(vector_store, embedding_model).retrieve(
        notebook_id="research",
        query="What does Contexta index?",
        top_k=5,
    )
    assert len(retrieved) == result["chunk_count"]


def test_ingest_pptx_preserves_slide_number(dependencies):
    vector_store, embedding_model = dependencies
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    textbox = slide.shapes.add_textbox(
        Inches(1), Inches(1), Inches(5), Inches(1)
    )
    textbox.text = "A slide about retrieval augmented generation."
    stream = BytesIO()
    presentation.save(stream)

    result = ingest_uploaded_document(
        file_name="slides.pptx",
        file_content=stream.getvalue(),
        notebook_id="slides",
        vector_store=vector_store,
        embedding_model=embedding_model,
    )

    stored = vector_store.get_notebook("slides").get(include=["metadatas"])
    assert result["chunk_count"] == 1
    assert stored["metadatas"][0]["slide_number"] == 1


def test_ingest_pdf_without_extractable_text_fails(dependencies):
    vector_store, embedding_model = dependencies
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    stream = BytesIO()
    writer.write(stream)

    with pytest.raises(ValueError, match="No extractable text"):
        ingest_uploaded_document(
            file_name="blank.pdf",
            file_content=stream.getvalue(),
            notebook_id="empty",
            vector_store=vector_store,
            embedding_model=embedding_model,
        )


def test_ingest_rejects_unsupported_file_type(dependencies):
    vector_store, embedding_model = dependencies

    with pytest.raises(ValueError, match="Only PDF, PPTX, and TXT"):
        ingest_uploaded_document(
            file_name="archive.zip",
            file_content=b"not a supported document",
            notebook_id="research",
            vector_store=vector_store,
            embedding_model=embedding_model,
        )
