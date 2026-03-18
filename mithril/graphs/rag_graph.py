"""RAG (Retrieval Augmented Generation) graph scaffold.

Graph topology
--------------

    START
      │
      ▼
  retriever_node          — fetches relevant context documents
      │
      ▼
  rag_reasoning_node      — LLM answers using retrieved context
      │
      ▼
     END

Swap ``retrieve`` in ``retriever_node`` for a real vector store backed
retriever once you have embeddings configured.
"""

from langchain_core.messages import SystemMessage

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from mithril.agents.chat_agent import build_chat_model
from mithril.retrieval.retriever import retrieve
from mithril.state.agent_state import AgentState


def retriever_node(state: AgentState) -> dict:
    """Fetch context documents for the latest user message.

    Parameters
    ----------
    state:
        Current ``AgentState``. Reads the last message as the query.

    Returns
    -------
    dict
        Partial state update with ``context_documents`` populated.
    """
    last_message = state["messages"][-1]
    query: str = (
        last_message.content
        if isinstance(last_message.content, str)
        else str(last_message.content)
    )
    documents = retrieve(query)
    return {"context_documents": documents}


def rag_reasoning_node(state: AgentState) -> dict:
    """Answer the user's question using the retrieved context.

    A ``SystemMessage`` is prepended to the conversation that injects the
    retrieved chunks so the LLM can ground its answer.

    Parameters
    ----------
    state:
        Current ``AgentState``. Reads ``context_documents`` and
        ``messages``.

    Returns
    -------
    dict
        Partial state update with the new AI response appended to
        ``messages``.
    """
    model = build_chat_model()

    context_chunks = state.get("context_documents", [])
    context_text = "\n\n".join(context_chunks) if context_chunks else "No context retrieved."

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. Use ONLY the following context to "
            "answer the user's question. If the context does not contain "
            "enough information, say so honestly.\n\n"
            f"CONTEXT:\n{context_text}"
        )
    )

    augmented_messages = [system_message, *state["messages"]]
    response = model.invoke(augmented_messages)
    return {"messages": [response]}


def build_rag_graph() -> CompiledStateGraph:
    """Construct and compile the RAG graph.

    Returns
    -------
    CompiledStateGraph
        A runnable LangGraph graph with retrieval augmentation.
    """
    builder: StateGraph = StateGraph(AgentState)

    builder.add_node("retriever_node", retriever_node)
    builder.add_node("rag_reasoning_node", rag_reasoning_node)

    builder.add_edge(START, "retriever_node")
    builder.add_edge("retriever_node", "rag_reasoning_node")
    builder.add_edge("rag_reasoning_node", END)

    return builder.compile()
