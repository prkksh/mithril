"""Tool-calling graph with a reasoning / tool-execution loop.

Graph topology
--------------

    START
      │
      ▼
  reasoning_node  ◄────────────┐
      │                        │
      │  (tools_condition)      │
      ├──► tools ──► tool_node ─┘
      │
      └──► END  (no tool calls)

The conditional edge ``tools_condition`` (from ``langgraph.prebuilt``)
inspects the last message: if it contains tool-call requests it routes
to ``tool_node``, otherwise it routes to END. After ``tool_node``
executes the tools it feeds the results back to ``reasoning_node`` for
a final natural-language response.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from mithril.agents.tool_agent import TOOLS, reasoning_node
from mithril.state.agent_state import AgentState


def build_tool_graph() -> CompiledStateGraph:
    """Construct and compile the tool-calling graph.

    Returns
    -------
    CompiledStateGraph
        A runnable LangGraph graph with tool support.
    """
    builder: StateGraph = StateGraph(AgentState)

    # Nodes
    builder.add_node("reasoning_node", reasoning_node)
    builder.add_node("tool_node", ToolNode(TOOLS))

    # Edges
    builder.add_edge(START, "reasoning_node")
    builder.add_conditional_edges(
        "reasoning_node",
        tools_condition,
        # Map condition output → target node
        {"tools": "tool_node", END: END},
    )
    # After tools run, go back to the LLM for a final answer.
    builder.add_edge("tool_node", "reasoning_node")

    return builder.compile()
