"""LangChain RAG chain for Contexta.

Combines retrieval and generation using LangChain's Runnable interface,
providing a clean, idiomatic alternative to the LangGraph agentic workflow.
"""

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from backend.app.embeddings.embedding_model import EmbeddingModel
from backend.app.generation.context_formatter import format_context
from backend.app.generation.prompts import build_messages
from backend.app.llm_client import LLMClient
from backend.app.retrieval.retriever import Retriever
from backend.app.vectorstore.chroma_store import ChromaStore


class ContextaRagChain:
    """
    LangChain-powered RAG chain for document-grounded question answering.

    Wires together:
    - ChromaStore (LangChain Chroma) for vector storage
    - EmbeddingModel (LangChain HuggingFaceEmbeddings) for embeddings
    - Retriever for semantic search
    - LLMClient (LangChain ChatGroq/ChatOpenAI) for generation
    """

    def __init__(
        self,
        retriever: Retriever | None = None,
        llm_client: LLMClient | None = None,
        top_k: int = 5,
    ) -> None:
        self.vector_store = ChromaStore()
        self.embedding_model = EmbeddingModel()
        self.retriever = retriever or Retriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
        )
        self.llm_client = llm_client or LLMClient()
        self.top_k = top_k

        self._prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers questions based on provided document context. "
                       "Answer using only the information from the retrieved sources. "
                       "If the answer cannot be determined from the context, say so."),
            ("user", "Question: {question}\n\nContext:\n{context}"),
        ])

        self._chain = (
            {
                "question": RunnablePassthrough(),
                "context": self._retrieve_and_format,
            }
            | self._prompt
            | self.llm_client._client
            | StrOutputParser()
        )

    def _retrieve_and_format(self, question: str) -> str:
        """Retrieve relevant chunks and format them as context."""
        chunks = self.retriever.retrieve(
            notebook_id="",  # Will be overridden per-call
            query=question,
            top_k=self.top_k,
        )
        return format_context(chunks)

    def invoke(
        self,
        question: str,
        notebook_id: str,
    ) -> str:
        """Run the RAG chain for a question against a specific notebook."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(notebook_id, str) or not notebook_id.strip():
            raise ValueError("notebook_id must be a non-empty string")

        chunks = self.retriever.retrieve(
            notebook_id=notebook_id,
            query=question,
            top_k=self.top_k,
        )
        context = format_context(chunks)

        messages = build_messages(question, context)
        response = self.llm_client.generate(messages)

        if not isinstance(response, str) or not response.strip():
            raise ValueError("LLM returned an empty response")

        return response.strip()

    def as_langchain_chain(self):
        """Return the underlying LangChain Runnable chain (without notebook filtering)."""
        return self._chain


def build_rag_chain(
    vector_store: ChromaStore | None = None,
    embedding_model: EmbeddingModel | None = None,
    llm_client: LLMClient | None = None,
    top_k: int = 5,
) -> ContextaRagChain:
    """Factory function to build a ContextaRagChain with shared resources."""
    vs = vector_store or ChromaStore()
    em = embedding_model or EmbeddingModel()
    retriever = Retriever(vector_store=vs, embedding_model=em)
    llm = llm_client or LLMClient()
    return ContextaRagChain(
        retriever=retriever,
        llm_client=llm,
        top_k=top_k,
    )
