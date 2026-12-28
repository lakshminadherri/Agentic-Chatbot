import os
from tavily import TavilyClient
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

def get_tools(tavily_api_key=None):
    # An explicit client keeps each Streamlit session's key isolated.
    client = TavilyClient(api_key=tavily_api_key or os.getenv("TAVILY_API_KEY"))

    @tool
    def tavily_search(query: str) -> list[dict]:
        """Search the web for current information and return source links and snippets."""
        result = client.search(query=query, max_results=2, search_depth="basic", include_answer=False)
        return [
            {"title": str(item.get("title") or "")[:160],
             "url": item.get("url"), "content": str(item.get("content") or "")[:700]}
            for item in result.get("results", [])
        ]
    return [tavily_search]

def create_tool_node(tools):
    return ToolNode(tools=tools)
