"""Strongly typed LangGraph state shared across all agent graphs."""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Central state object for mithril agents.

    Fields
    ------
    messages:
        Conversation history. The ``add_messages`` reducer appends new
        messages rather than replacing the list on every state update.
    tool_results:
        Raw results returned by tool executions within the current turn.
        Replaced wholesale on each update (no reducer).
    context_documents:
        Chunks of text retrieved from the vector store and injected into
        the LLM prompt during RAG workflows.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    tool_results: list[dict]
    context_documents: list[str]
