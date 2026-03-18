"""Basic chat graph: START → chat_node → END.

This is the simplest possible LangGraph workflow. Use it to verify your
environment and understand how state flows through a graph before adding
tools or retrieval.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from mithril.agents.chat_agent import chat_node
from mithril.state.agent_state import AgentState


def build_basic_graph() -> CompiledStateGraph:
    """Construct and compile the basic chat graph.

    Graph topology
    --------------
    START ──► chat_node ──► END

    Returns
    -------
    CompiledStateGraph
        A runnable LangGraph graph. Call ``.invoke(state)`` or
        ``.stream(state)`` to execute it.
    """
    builder: StateGraph = StateGraph(AgentState)

    builder.add_node("chat_node", chat_node)

    builder.add_edge(START, "chat_node")
    builder.add_edge("chat_node", END)

    return builder.compile()
