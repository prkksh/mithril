"""Retriever module — wraps the vector store and exposes a clean API.

``retrieve(query)`` is used directly inside ``rag_graph.py``. To swap
the underlying store, update ``build_retriever`` only; no graph code
needs to change.
"""

from __future__ import annotations

from langchain_core.documents import Document

from mithril.retrieval.vector_store import MockVectorStore

# ---------------------------------------------------------------------------
# Seed documents
# ---------------------------------------------------------------------------
_SEED_DOCUMENTS: list[Document] = [
    Document(
        page_content=(
            "LangGraph is a framework built on top of LangChain for creating "
            "stateful, multi-actor applications with LLMs. It models agent "
            "workflows as directed graphs where nodes are processing steps and "
            "edges define transitions."
        ),
        metadata={"source": "langgraph_docs"},
    ),
    Document(
        page_content=(
            "Retrieval Augmented Generation (RAG) is a technique that enhances "
            "LLM responses by first retrieving relevant documents from a "
            "knowledge base and injecting them into the prompt as context."
        ),
        metadata={"source": "rag_overview"},
    ),
    Document(
        page_content=(
            "mithril is a modular experimentation lab for building AI agents "
            "using LangGraph. It provides ready-made graphs for chat, tool "
            "calling, and RAG workflows so engineers can learn agent "
            "architectures incrementally."
        ),
        metadata={"source": "mithril_readme"},
    ),
    Document(
        page_content=(
            "AWS Bedrock is a managed service that provides access to foundation "
            "models from Amazon and third-party providers via a unified API. "
            "LangChain integrates with Bedrock through the ChatBedrock wrapper."
        ),
        metadata={"source": "aws_bedrock_overview"},
    ),
]


def build_retriever() -> MockVectorStore:
    """Create and seed the vector store."""
    store = MockVectorStore()
    store.add_documents(_SEED_DOCUMENTS)
    return store


def retrieve(query: str, k: int = 4) -> list[str]:
    """Retrieve the top-k document chunks relevant to *query*.

    Parameters
    ----------
    query:
        The user's question or search string.
    k:
        Maximum number of documents to return.

    Returns
    -------
    list[str]
        Plain text content of the retrieved documents.
    """
    store = build_retriever()
    docs = store.similarity_search(query, k=k)
    return [doc.page_content for doc in docs]
