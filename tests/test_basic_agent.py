"""Tests for the basic chat graph (no tools, no retrieval)."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from mithril.graphs.basic_graph import build_basic_graph
from mithril.state.agent_state import AgentState


def _initial_state(text: str = "Hello") -> AgentState:
    return AgentState(
        messages=[HumanMessage(content=text)],
        tool_results=[],
        context_documents=[],
    )


# ---------------------------------------------------------------------------
# Structural tests (no LLM calls needed)
# ---------------------------------------------------------------------------


def test_basic_graph_builds() -> None:
    """Graph should compile without raising."""
    graph = build_basic_graph()
    assert graph is not None


def test_basic_graph_has_chat_node() -> None:
    """Compiled graph should expose 'chat_node' as a named node."""
    graph = build_basic_graph()
    assert "chat_node" in graph.get_graph().nodes


# ---------------------------------------------------------------------------
# Behavioural tests (LLM is mocked)
# ---------------------------------------------------------------------------


@patch("mithril.agents.chat_agent.ChatOpenAI")
def test_basic_graph_returns_ai_message(mock_openai: MagicMock) -> None:
    """Graph should return exactly one AI message appended to history."""
    mock_instance = MagicMock()
    mock_instance.invoke.return_value = AIMessage(content="Hello! How can I help?")
    mock_openai.return_value = mock_instance

    graph = build_basic_graph()
    result = graph.invoke(_initial_state("Hello"))

    assert "messages" in result
    messages = result["messages"]
    assert len(messages) >= 2  # original human + at least one AI
    last = messages[-1]
    assert isinstance(last, AIMessage)
    assert last.content == "Hello! How can I help?"


@patch("mithril.agents.chat_agent.ChatOpenAI")
def test_basic_graph_preserves_history(mock_openai: MagicMock) -> None:
    """State should contain both the user message and the AI reply."""
    mock_instance = MagicMock()
    mock_instance.invoke.return_value = AIMessage(content="Sure!")
    mock_openai.return_value = mock_instance

    graph = build_basic_graph()
    result = graph.invoke(_initial_state("Can you help?"))

    contents = [m.content for m in result["messages"]]
    assert "Can you help?" in contents
    assert "Sure!" in contents


@patch("mithril.agents.chat_agent.ChatOpenAI")
def test_basic_graph_empty_tool_results(mock_openai: MagicMock) -> None:
    """tool_results should remain empty in the basic graph."""
    mock_instance = MagicMock()
    mock_instance.invoke.return_value = AIMessage(content="OK")
    mock_openai.return_value = mock_instance

    graph = build_basic_graph()
    result = graph.invoke(_initial_state())

    assert result.get("tool_results") == []
