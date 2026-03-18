"""Entry-point script for running the mithril agent from the command line.

Usage
-----
    poetry run python run_agent.py
    poetry run python run_agent.py --graph tool
    poetry run python run_agent.py --graph rag --prompt "What is RAG?"

Supported graph options: ``basic`` (default), ``tool``, ``rag``.
"""

from __future__ import annotations

import argparse
import sys

# Load environment variables before importing any project modules so that
# settings.py picks them up correctly.
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage  # noqa: E402

from mithril.state.agent_state import AgentState  # noqa: E402


_DEFAULT_PROMPT = "What is LangGraph and how does it help build AI agents?"


def _build_initial_state(prompt: str) -> AgentState:
    return AgentState(
        messages=[HumanMessage(content=prompt)],
        tool_results=[],
        context_documents=[],
    )


def _run_basic(prompt: str) -> None:
    from mithril.graphs.basic_graph import build_basic_graph

    print("[graph] basic chat (START → chat_node → END)\n")
    graph = build_basic_graph()
    result = graph.invoke(_build_initial_state(prompt))
    print("Response:", result["messages"][-1].content)


def _run_tool(prompt: str) -> None:
    from mithril.graphs.tool_graph import build_tool_graph

    print("[graph] tool-calling (reasoning ↔ tool_node loop)\n")
    graph = build_tool_graph()
    result = graph.invoke(_build_initial_state(prompt))
    print("Response:", result["messages"][-1].content)


def _run_rag(prompt: str) -> None:
    from mithril.graphs.rag_graph import build_rag_graph

    print("[graph] RAG (retriever_node → rag_reasoning_node → END)\n")
    graph = build_rag_graph()
    result = graph.invoke(_build_initial_state(prompt))
    print("Response:", result["messages"][-1].content)


_RUNNERS = {
    "basic": _run_basic,
    "tool": _run_tool,
    "rag": _run_rag,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a mithril agent graph.")
    parser.add_argument(
        "--graph",
        choices=list(_RUNNERS),
        default="basic",
        help="Which graph to run (default: basic).",
    )
    parser.add_argument(
        "--prompt",
        default=_DEFAULT_PROMPT,
        help="The user prompt to send to the agent.",
    )
    args = parser.parse_args()

    print(f"Prompt : {args.prompt}\n")
    print("-" * 60)

    try:
        _RUNNERS[args.graph](args.prompt)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[error] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
