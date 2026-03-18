"""In-memory mock vector store.

Replace ``MockVectorStore`` with a production-grade store such as:
- ``langchain_community.vectorstores.FAISS``
- ``langchain_community.vectorstores.Chroma``
- ``langchain_community.vectorstores.Pinecone``

The interface is intentionally kept minimal so that swapping backends
requires only changing ``build_retriever`` in ``retriever.py``.
"""

from __future__ import annotations

from langchain_core.documents import Document


class MockVectorStore:
    """Simple list-backed store that returns documents in insertion order."""

    def __init__(self) -> None:
        self._documents: list[Document] = []

    def add_documents(self, documents: list[Document]) -> None:
        """Add documents to the store."""
        self._documents.extend(documents)

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """Return the first *k* documents regardless of query relevance.

        In a real implementation this would compute embeddings and rank by
        cosine similarity.
        """
        # TODO: replace with real embedding-based retrieval.
        _ = query  # query unused in placeholder
        return self._documents[:k]
