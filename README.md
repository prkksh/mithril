# mithril

> A modular experimentation lab for building AI agents with LangGraph.

---

## What is LangGraph?

[LangGraph](https://github.com/langchain-ai/langgraph) is a framework built on top of LangChain for creating **stateful, multi-actor applications** with large language models. It models agent workflows as **directed graphs** where:

- **Nodes** are processing steps (LLM calls, tool executions, retrieval, etc.)
- **Edges** define transitions between nodes
- **State** is a typed dictionary that flows through the graph and is updated at each step

LangGraph makes it straightforward to implement patterns like:

- Simple chat agents
- Tool-calling loops (ReAct-style)
- Retrieval Augmented Generation (RAG)
- Multi-agent orchestration
- Human-in-the-loop workflows

---

## What is mithril?

mithril is a batteries-included experimentation lab that gives engineers a clean, runnable starting point for learning and extending LangGraph-based agent architectures.

Out of the box it ships with:

| Component | Description |
|---|---|
| `graphs/basic_graph.py` | Minimal chat graph: `START → chat_node → END` |
| `graphs/tool_graph.py` | Tool-calling loop with `calculator` and `search` tools |
| `graphs/rag_graph.py` | RAG scaffold: retrieve → reason → answer |
| `tools/calculator_tool.py` | Fully working arithmetic tool |
| `tools/search_tool.py` | Placeholder search tool (swap with Tavily / SerpAPI) |
| `retrieval/` | Mock vector store — drop-in for FAISS / Chroma |
| `state/agent_state.py` | Typed `AgentState` shared by all graphs |
| `config/settings.py` | Centralised env config via `python-dotenv` |

---

## Requirements

- Python 3.10+
- [Poetry](https://python-poetry.org/docs/#installation)
- An [OpenAI API key](https://platform.openai.com/api-keys)

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/your-org/mithril.git
cd mithril

# 2. Install dependencies
make install          # equivalent to: poetry install

# 3. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

---

## Running the agent

```bash
# Basic chat agent (default)
make run

# Or choose a graph explicitly
poetry run python run_agent.py --graph basic  --prompt "Explain embeddings."
poetry run python run_agent.py --graph tool   --prompt "What is 128 divided by 4?"
poetry run python run_agent.py --graph rag    --prompt "What is mithril?"
```

**Available graphs**

| Flag | Graph | Description |
|---|---|---|
| `basic` | `basic_graph` | Simple chat, no tools |
| `tool` | `tool_graph` | LLM + tool-calling loop |
| `rag` | `rag_graph` | Retrieval augmented generation |

---

## Running CI checks

```bash
make ci           # format + lint + typecheck + test (full quality gate)

make format       # black + ruff --fix
make lint         # ruff (read-only)
make typecheck    # mypy
make test         # pytest with coverage
make prebuild     # poetry check + import smoke test
```

---

## Project structure

```
mithril/
├── mithril/
│   ├── agents/
│   │   ├── chat_agent.py       # chat_node — simple LLM conversation
│   │   └── tool_agent.py       # reasoning_node — LLM with tools bound
│   ├── config/
│   │   └── settings.py         # env vars loaded from .env
│   ├── graphs/
│   │   ├── basic_graph.py      # START → chat_node → END
│   │   ├── tool_graph.py       # reasoning ↔ tool_node loop
│   │   └── rag_graph.py        # retriever → reasoning → END
│   ├── retrieval/
│   │   ├── retriever.py        # retrieve(query) public API
│   │   └── vector_store.py     # MockVectorStore (swap for FAISS/Chroma)
│   ├── state/
│   │   └── agent_state.py      # AgentState TypedDict
│   └── tools/
│       ├── calculator_tool.py  # @tool — arithmetic
│       └── search_tool.py      # @tool — placeholder search
├── tests/
│   ├── test_basic_agent.py
│   └── test_tool_agent.py
├── run_agent.py                # CLI entry-point
├── Makefile
├── pyproject.toml
├── .env.example
├── .gitignore
└── .pre-commit-config.yaml
```

---

## Extending mithril

### Adding a new tool

1. Create `mithril/tools/my_tool.py`:

```python
from langchain_core.tools import tool

@tool
def my_tool(input: str) -> str:
    """Describe what the tool does."""
    return f"Result for: {input}"
```

2. Register it in `mithril/agents/tool_agent.py`:

```python
from mithril.tools.my_tool import my_tool

TOOLS = [calculator, search, my_tool]
```

That's it — `ToolNode` picks it up automatically.

### Adding a new graph

1. Create `mithril/graphs/my_graph.py`:

```python
from langgraph.graph import END, START, StateGraph
from mithril.state.agent_state import AgentState

def build_my_graph():
    builder = StateGraph(AgentState)
    builder.add_node("my_node", my_node_fn)
    builder.add_edge(START, "my_node")
    builder.add_edge("my_node", END)
    return builder.compile()
```

2. Wire it into `run_agent.py` under `_RUNNERS`.

### Swapping the vector store

Replace `MockVectorStore` in `mithril/retrieval/retriever.py` with a real store:

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

def build_retriever():
    embeddings = OpenAIEmbeddings()
    return FAISS.load_local("vector_store/", embeddings)
```

### Using AWS Bedrock

```python
from langchain_aws import ChatBedrock

model = ChatBedrock(model_id="anthropic.claude-3-5-sonnet-20241022-v2:0")
```

Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION` in your `.env`.

---

## Pre-commit hooks

```bash
# Install hooks (one-time)
poetry run pre-commit install

# Run manually against all files
poetry run pre-commit run --all-files
```

---

## License

MIT
