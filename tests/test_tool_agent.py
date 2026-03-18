"""Tests for the tool-calling agent graph and individual tools."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from mithril.graphs.tool_graph import build_tool_graph
from mithril.state.agent_state import AgentState
from mithril.tools.calculator_tool import calculator
from mithril.tools.search_tool import search


def _initial_state(text: str = "What is 6 plus 7?") -> AgentState:
    return AgentState(
        messages=[HumanMessage(content=text)],
        tool_results=[],
        context_documents=[],
    )


# ---------------------------------------------------------------------------
# Calculator tool unit tests
# ---------------------------------------------------------------------------


def test_calculator_add() -> None:
    assert calculator.invoke({"a": 3.0, "b": 4.0, "operation": "add"}) == "7"


def test_calculator_subtract() -> None:
    assert calculator.invoke({"a": 10.0, "b": 3.0, "operation": "subtract"}) == "7"


def test_calculator_multiply() -> None:
    assert calculator.invoke({"a": 6.0, "b": 7.0, "operation": "multiply"}) == "42"


def test_calculator_divide() -> None:
    assert calculator.invoke({"a": 10.0, "b": 2.0, "operation": "divide"}) == "5"


def test_calculator_divide_by_zero() -> None:
    result = calculator.invoke({"a": 5.0, "b": 0.0, "operation": "divide"})
    assert "division by zero" in result.lower()


def test_calculator_unknown_operation() -> None:
    result = calculator.invoke({"a": 1.0, "b": 2.0, "operation": "modulo"})
    assert "unknown operation" in result.lower()


def test_calculator_default_operation() -> None:
    """Default operation is 'add'."""
    assert calculator.invoke({"a": 1.0, "b": 1.0}) == "2"


# ---------------------------------------------------------------------------
# Search tool unit tests
# ---------------------------------------------------------------------------


def test_search_returns_string() -> None:
    result = search.invoke({"query": "LangGraph tutorial"})
    assert isinstance(result, str)
    assert len(result) > 0


def test_search_echoes_query() -> None:
    result = search.invoke({"query": "mithril"})
    assert "mithril" in result


# ---------------------------------------------------------------------------
# Tool graph structural tests
# ---------------------------------------------------------------------------


def test_tool_graph_builds() -> None:
    """Graph should compile without raising."""
    graph = build_tool_graph()
    assert graph is not None


def test_tool_graph_has_expected_nodes() -> None:
    graph = build_tool_graph()
    nodes = graph.get_graph().nodes
    assert "reasoning_node" in nodes
    assert "tool_node" in nodes


# ---------------------------------------------------------------------------
# Tool graph behavioural tests (LLM mocked — no tool call branch)
# ---------------------------------------------------------------------------


@patch("mithril.agents.tool_agent.ChatOpenAI")
def test_tool_graph_direct_answer(mock_openai: MagicMock) -> None:
    """When the LLM responds without tool calls the graph should terminate."""
    mock_model = MagicMock()
    mock_bound = MagicMock()
    # AIMessage with no tool_calls attribute → tools_condition routes to END
    ai_reply = AIMessage(content="The answer is 42.")
    ai_reply.tool_calls = []  # type: ignore[attr-defined]
    mock_bound.invoke.return_value = ai_reply
    mock_model.bind_tools.return_value = mock_bound
    mock_openai.return_value = mock_model

    graph = build_tool_graph()
    result = graph.invoke(_initial_state("What is the meaning of life?"))

    assert "messages" in result
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert "42" in last.content
