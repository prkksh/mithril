"""Simple chat agent node — no tools, just an LLM conversation loop."""

from langchain_openai import ChatOpenAI

from mithril.config.settings import MODEL_NAME, OPENAI_API_KEY
from mithril.state.agent_state import AgentState


def build_chat_model() -> ChatOpenAI:
    """Instantiate the ChatOpenAI model from project settings."""
    return ChatOpenAI(model=MODEL_NAME, api_key=OPENAI_API_KEY)  # type: ignore[arg-type]


def chat_node(state: AgentState) -> dict:
    """LangGraph node: pass the full message history to the LLM and return the reply.

    Parameters
    ----------
    state:
        Current ``AgentState``. Only ``messages`` is consumed here.

    Returns
    -------
    dict
        A partial state update containing the new AI message. LangGraph
        merges this with the existing state using the ``add_messages``
        reducer, so previous messages are not lost.
    """
    model = build_chat_model()
    response = model.invoke(state["messages"])
    return {"messages": [response]}
