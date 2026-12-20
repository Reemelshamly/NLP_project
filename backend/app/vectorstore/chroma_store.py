
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from uuid import uuid4

import numpy as np
import re
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings


def sanitize_collection_name(name: str) -> str:
    """Sanitize a notebook name for use as a ChromaDB collection name.

    ChromaDB collection names must match ^[a-zA-Z0-9._-]{3,512}$ and must
    start and end with an alphanumeric character.
    """

    sanitized = re.sub(r"[^a-zA-Z0-9._-]", "-", name.strip())
    sanitized = re.sub(r"-+", "-", sanitized).strip("-")
    if not sanitized:
        sanitized = "notebook"
    if len(sanitized) > 512:
        sanitized = sanitized[:512].strip("-")
    return sanitized


class ChromaStore:
    """
    Persistent ChromaDB storage for document chunks and embeddings.

    Uses LangChain's Chroma integration under the hood.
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

        self._embedding_function: Optional[Embeddings] = None
        self._chroma_by_collection: Dict[str, Chroma] = {}
        self.client = None

    def _get_embedding_function(self) -> Embeddings:
        """Get or create a LangChain-compatible embedding function."""
        if self._embedding_function is None:
            from backend.app.embeddings.embedding_model import EmbeddingModel

            self._embedding_function = _LangChainEmbeddingWrapper(
                EmbeddingModel()
            )
        return self._embedding_function

    def _get_chroma(self, collection_name: str) -> Chroma:
        """Get or create a LangChain Chroma instance for a collection."""
        if collection_name in self._chroma_by_collection:
            return self._chroma_by_collection[collection_name]

        chroma = Chroma(
            collection_name=collection_name,
            embedding_function=self._get_embedding_function(),
            persist_directory=str(self.persist_directory),
        )
        self._chroma_by_collection[collection_name] = chroma
        if self.client is None:
            self.client = chroma._client
        return chroma

    def create_collection(
        self,
        collection_name: str = "document_chunks"
    ):
        """Create a collection or return it if it already exists."""

        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string")

        chroma = self._get_chroma(collection_name)
        return chroma._collection

    def create_notebook(self, notebook_id: str):
        """
        Create an isolated collection for a notebook.

        Duplicate notebook IDs are rejected.
        """

        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError("notebook_id must be a non-empty string")

        collection_name = f"notebook_{sanitize_collection_name(notebook_id)}"

        # Ensure client is initialized
        if self.client is None:
            self._get_chroma("init")

        existing_collections = {
            collection.name
            for collection in self.client.list_collections()
        }

        if collection_name in existing_collections:
            raise ValueError(
                f"Notebook '{notebook_id}' already exists"
            )

        return self.create_collection(collection_name)

    def get_notebook(self, notebook_id: str):
        """
        Retrieve an existing notebook collection.
        """

        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError("notebook_id must be a non-empty string")

        collection_name = f"notebook_{sanitize_collection_name(notebook_id)}"

        # Ensure client is initialized
        if self.client is None:
            self._get_chroma("init")

        existing = {
            collection.name
            for collection in self.client.list_collections()
        }

        if collection_name not in existing:
            raise ValueError(
                f"Notebook '{notebook_id}' does not exist"
            )

        chroma = self._get_chroma(collection_name)
        return chroma._collection

    def list_notebooks(self) -> List[str]:
        """
        Return all notebook IDs managed by this store.
        """

        if self.client is None:
            self._get_chroma("init")

        collections = self.client.list_collections()

        return sorted(
            collection.name.replace("notebook_", "", 1)
            for collection in collections
            if collection.name.startswith("notebook_")
        )

    def list_documents(self, notebook_id: str) -> List[str]:
        """
        Return unique document names belonging to a notebook.
        Falls back to document IDs when names are not stored in metadata.
        """

        collection = self.get_notebook(notebook_id)

        results = collection.get(
            include=["metadatas"]
        )

        document_names = {
            metadata.get("document_name")
            or metadata.get("source")
            or metadata.get("document_id")
            for metadata in results["metadatas"]
            if metadata
        }
        document_names.discard(None)

        return sorted(document_names)

    def delete_notebook(self, notebook_id: str) -> None:
        """
        Delete a notebook and all its stored chunks.
        """

        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError("notebook_id must be a non-empty string")

        collection_name = f"notebook_{sanitize_collection_name(notebook_id)}"

        if self.client is None:
            self._get_chroma("init")

        try:
            self.client.get_collection(name=collection_name)
        except ValueError:
            raise ValueError(
                f"Notebook '{notebook_id}' does not exist"
            )

        self.client.delete_collection(name=collection_name)
        if collection_name in self._chroma_by_collection:
            del self._chroma_by_collection[collection_name]

    def add_notebook_chunks(
        self,
        notebook_id: str,
        document_id: str,
        chunks: List[str],
        embeddings: Sequence,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add document chunks to an existing notebook.

        Each chunk receives its document_id in metadata.
        """

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string")

        # Ensure the notebook already exists.
        collection = self.get_notebook(notebook_id)

        # Prepare document metadata.
        if metadatas is None:
            notebook_metadatas = [
                {"document_id": document_id}
                for _ in chunks
            ]
        else:
            if not isinstance(metadatas, list):
                raise TypeError("metadatas must be a list")

            notebook_metadatas = []

            for metadata in metadatas:
                if not isinstance(metadata, dict):
                    raise TypeError("Each metadata record must be a dictionary")

                current_metadata = metadata.copy()

                if (
                    "document_id" in current_metadata
                    and current_metadata["document_id"] != document_id
                ):
                    raise ValueError(
                        "Metadata document_id does not match document_id"
                    )

                current_metadata["document_id"] = document_id
                notebook_metadatas.append(current_metadata)

        # Reuse Member 1's existing insertion method.
        return self.add_chunks(
            collection_name=collection.name,
            chunks=chunks,
            embeddings=embeddings,
            metadatas=notebook_metadatas,
            ids=ids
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

                    if isinstance(value, float) and not np.isfinite(value):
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

        collection = self._get_chroma(collection_name)._collection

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

        collection = self._get_chroma(collection_name)._collection

        collection.delete(
            where={document_id_key: document_id}
        )

    def count(self, collection_name: str) -> int:
        """Return the number of stored chunks."""

        collection = self._get_chroma(collection_name)._collection

        return collection.count()


class _LangChainEmbeddingWrapper:
    """Wrap EmbeddingModel to satisfy LangChain's Embeddings interface."""

    def __init__(self, embedding_model):
        self._embedding_model = embedding_model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self._embedding_model.generate_embeddings(
            texts, input_type="passage"
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embeddings = self._embedding_model.generate_embeddings(
            [text], input_type="query"
        )
        return embeddings[0].tolist()
