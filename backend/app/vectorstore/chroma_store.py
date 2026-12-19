
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from uuid import uuid4

import math
import numpy as np
import chromadb


class ChromaStore:
    """
    Persistent ChromaDB storage for document chunks and embeddings.

    Embeddings are generated externally by EmbeddingModel and passed
    directly to this class.
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None
    ):
        if persist_directory is None:
            project_root = Path(__file__).resolve().parents[3]
            persist_directory = (
                project_root / "backend" / "data" / "chroma_db"
            )

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

    def create_collection(
        self,
        collection_name: str = "document_chunks"
    ):
        """Create a collection or return it if it already exists."""

        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string")

        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        collection_name: str,
        chunks: List[str],
        embeddings: Sequence,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Store chunks, their precomputed embeddings and metadata.

        Returns the IDs assigned to the stored chunks.
        """

        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list")

        if not chunks:
            return []

        if not all(isinstance(chunk, str) and chunk.strip() for chunk in chunks):
            raise ValueError("All chunks must be non-empty strings")

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("embeddings must be a 2D array")

        if vectors.shape[0] != len(chunks):
            raise ValueError(
                "Number of embeddings must match number of chunks"
            )

        if vectors.shape[1] == 0:
            raise ValueError("Embedding dimension cannot be zero")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain finite values")

        if metadatas is not None:
            if not isinstance(metadatas, list):
                raise TypeError("metadatas must be a list")

            if len(metadatas) != len(chunks):
                raise ValueError(
                    "Number of metadata records must match number of chunks"
                )

            for metadata in metadatas:
                if not isinstance(metadata, dict) or not metadata:
                    raise ValueError(
                        "Each metadata record must be a non-empty dictionary"
                    )

                for key, value in metadata.items():
                    if not isinstance(key, str) or not key:
                        raise ValueError("Metadata keys must be non-empty strings")

                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError("Metadata values must be finite")

                    if not isinstance(value, (str, int, float, bool)):
                        raise TypeError(
                            f"Unsupported metadata value for '{key}'"
                        )

        if ids is None:
            ids = [str(uuid4()) for _ in chunks]
        elif not isinstance(ids, list):
            raise TypeError("ids must be a list")

        if len(ids) != len(chunks):
            raise ValueError("Number of IDs must match number of chunks")

        if not all(isinstance(item, str) and item.strip() for item in ids):
            raise ValueError("All IDs must be non-empty strings")

        if len(set(ids)) != len(ids):
            raise ValueError("Chunk IDs must be unique")

        collection = self.create_collection(collection_name)

        add_arguments = {
            "ids": ids,
            "documents": chunks,
            "embeddings": vectors.tolist()
        }

        if metadatas is not None:
            add_arguments["metadatas"] = metadatas

        collection.add(**add_arguments)

        return ids

    def get_chunks(
        self,
        collection_name: str,
        ids: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
        include: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Retrieve stored chunks by IDs or metadata filters."""

        collection = self.client.get_collection(
            name=collection_name
        )

        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than zero")

        if include is None:
            include = ["documents", "metadatas"]

        arguments = {"include": include}

        if ids is not None:
            arguments["ids"] = ids

        if where is not None:
            arguments["where"] = where

        if limit is not None:
            arguments["limit"] = limit

        return collection.get(**arguments)

    def delete_document(
        self,
        collection_name: str,
        document_id: str,
        document_id_key: str = "document_id"
    ) -> None:
        """Delete all chunks belonging to a document."""

        if not document_id:
            raise ValueError("document_id cannot be empty")

        collection = self.client.get_collection(
            name=collection_name
        )

        collection.delete(
            where={document_id_key: document_id}
        )

    def count(self, collection_name: str) -> int:
        """Return the number of stored chunks."""

        collection = self.client.get_collection(
            name=collection_name
        )

        return collection.count()
