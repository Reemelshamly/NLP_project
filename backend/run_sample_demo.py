"""Index the bundled course notes into an isolated Chroma demo collection."""

from pathlib import Path

from backend.app.embeddings.embedding_model import EmbeddingModel
from backend.app.ingestion.document_ingestor import ingest_uploaded_document
from backend.app.retrieval.retriever import Retriever
from backend.app.vectorstore.chroma_store import ChromaStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCUMENTS = PROJECT_ROOT / "data" / "sample_documents"
DEMO_NOTEBOOK_ID = "contexta_sample_demo"
DEMO_STORE = PROJECT_ROOT / "backend" / "data" / "sample_demo_chroma"
DEMO_QUERY = (
    "How do dense retrieval and BM25 work together, and what does a "
    "reranker add?"
)


def main() -> None:
    sample_files = sorted(SAMPLE_DOCUMENTS.glob("*.txt"))
    if not sample_files:
        raise FileNotFoundError(
            f"No TXT sample documents found in {SAMPLE_DOCUMENTS}."
        )

    vector_store = ChromaStore(persist_directory=str(DEMO_STORE))
    if DEMO_NOTEBOOK_ID in vector_store.list_notebooks():
        vector_store.delete_notebook(DEMO_NOTEBOOK_ID)
    vector_store.create_notebook(DEMO_NOTEBOOK_ID)

    embedding_model = EmbeddingModel()
    expected_chunk_count = 0
    for sample_file in sample_files:
        result = ingest_uploaded_document(
            file_name=sample_file.name,
            file_content=sample_file.read_bytes(),
            notebook_id=DEMO_NOTEBOOK_ID,
            vector_store=vector_store,
            embedding_model=embedding_model,
        )
        expected_chunk_count += result["chunk_count"]
        print(
            f"Indexed {result['file_name']}: "
            f"{result['chunk_count']} chunks."
        )

    collection = vector_store.get_notebook(DEMO_NOTEBOOK_ID)
    stored_chunk_count = collection.count()
    if stored_chunk_count != expected_chunk_count:
        raise RuntimeError(
            "Chroma chunk count did not match the ingestion result: "
            f"expected {expected_chunk_count}, found {stored_chunk_count}."
        )

    results = Retriever(vector_store, embedding_model).retrieve(
        notebook_id=DEMO_NOTEBOOK_ID,
        query=DEMO_QUERY,
        top_k=3,
    )
    if not results:
        raise RuntimeError("Chroma returned no results for the demo query.")

    print(
        f"\nChroma verification passed: {stored_chunk_count} chunks indexed; "
        f"{len(results)} matches retrieved."
    )
    print(f"Query: {DEMO_QUERY}")
    for rank, result in enumerate(results, start=1):
        source = result.get("metadata", {}).get("document_name", "unknown")
        excerpt = " ".join(result["text"].split())[:240]
        print(f"{rank}. {source}: {excerpt}")
    print(f"\nDemo collection: {DEMO_STORE}")
    print(
        "Only the dedicated sample-demo collection is replaced on each run; "
        "other notebook data is untouched."
    )


if __name__ == "__main__":
    main()
