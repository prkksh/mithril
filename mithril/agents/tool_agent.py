"""Tool-calling agent nodes.

``reasoning_node`` calls the LLM with tools bound. If the model decides
to call a tool, LangGraph routes to ``ToolNode``; otherwise the graph
terminates. After tool execution the graph loops back here for a final
response.
"""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from mithril.config.settings import MODEL_NAME, OPENAI_API_KEY
from mithril.state.agent_state import AgentState
from mithril.tools.calculator_tool import calculator
from mithril.tools.search_tool import search

# Registry of tools available to the agent.
TOOLS = [calculator, search]


def build_tool_model() -> BaseChatModel:
    """Return a ChatOpenAI instance with all registered tools bound."""
    model = ChatOpenAI(model=MODEL_NAME, api_key=OPENAI_API_KEY)  # type: ignore[arg-type]
    return model.bind_tools(TOOLS)


def reasoning_node(state: AgentState) -> dict:
    """LangGraph node: run the LLM and optionally emit tool-call requests.

    The LLM decides whether to invoke a tool. If it does, the message
    will contain ``tool_calls`` and LangGraph will route to ``ToolNode``
    via the ``tools_condition`` conditional edge. Otherwise the graph
    proceeds to END.

    Parameters
    ----------
    state:
        Current ``AgentState``.

    Returns
    -------
    dict
        Partial state update with the new AI message (which may contain
        embedded tool-call requests).
    """
    model = build_tool_model()
    response = model.invoke(state["messages"])
    return {"messages": [response]}
