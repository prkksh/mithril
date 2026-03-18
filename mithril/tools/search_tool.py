"""Search tool — placeholder returning mock results.

Replace the body of ``search`` with a real web-search integration
(e.g. Tavily, SerpAPI, Bing) when you are ready to go live.
"""

from langchain_core.tools import tool


@tool
def search(query: str) -> str:
    """Search the web for up-to-date information.

    Parameters
    ----------
    query:
        The search query string.

    Returns
    -------
    str
        Mock search results (placeholder implementation).
    """
    # ------------------------------------------------------------------
    # TODO: replace with a real search provider.
    # Example using Tavily:
    #   from langchain_community.tools.tavily_search import TavilySearchResults
    #   return TavilySearchResults().run(query)
    # ------------------------------------------------------------------
    mock_results = [
        f"Result 1 for '{query}': This is a placeholder search result.",
        f"Result 2 for '{query}': Replace this with a live search API.",
        f"Result 3 for '{query}': See search_tool.py for integration notes.",
    ]
    return "\n".join(mock_results)
