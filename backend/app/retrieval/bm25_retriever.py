
import re
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

from backend.app.vectorstore import ChromaStore


class BM25Retriever:
    """
    Retrieve relevant document chunks using BM25 keyword ranking.

    Each retrieval operation builds an index using only the selected
    notebook's chunks.
    """

    def __init__(self, vector_store: ChromaStore):
        if vector_store is None:
            raise ValueError("vector_store cannot be None")

        self.vector_store = vector_store

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Normalize text and extract Unicode-aware word tokens."""
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    def retrieve(
        self,
        notebook_id: str,
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k chunks ranked by BM25 relevance.

        Each result contains:
        - id: original chunk ID
        - text: original chunk text
        - metadata: original chunk metadata
        - score: BM25 relevance score (higher is better)
        """

        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError("notebook_id must be a non-empty string")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        # Access only the requested notebook.
        collection = self.vector_store.get_notebook(notebook_id)

        # Retrieve all chunks from this notebook.
        stored_chunks = collection.get(
            include=["documents", "metadatas"]
        )

        ids = stored_chunks.get("ids") or []
        documents = stored_chunks.get("documents") or []
        metadatas = stored_chunks.get("metadatas") or []

        if not ids:
            return []

        # Keep the original chunk information aligned.
        chunks = []

        for chunk_id, document, metadata in zip(
            ids, documents, metadatas
        ):
            if not isinstance(document, str) or not document.strip():
                continue

            tokens = self._tokenize(document)

            if not tokens:
                continue

            chunks.append({
                "id": chunk_id,
                "text": document,
                "metadata": metadata,
                "tokens": tokens
            })

        if not chunks:
            return []

        # Build a BM25 index for this notebook.
        corpus = [chunk["tokens"] for chunk in chunks]
        bm25 = BM25Okapi(corpus)

        scores = bm25.get_scores(query_tokens)

        # Sort by descending score. Original order breaks ties.
        ranked_indices = sorted(
            range(len(chunks)),
            key=lambda index: (-float(scores[index]), index)
        )

        results = []

        for index in ranked_indices[:top_k]:
            chunk = chunks[index]

            results.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": float(scores[index])
            })

        return results
