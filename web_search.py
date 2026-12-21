
import os
from dotenv import load_dotenv
from tavily import TavilyClient

# Load environment variables
load_dotenv()

API_KEY = os.getenv("TAVILY_API_KEY")

# Initialize Tavily
client = TavilyClient(api_key=API_KEY) if API_KEY else None


def search_web(query, max_results=5):
    """
    Search the internet and return relevant information.
    """

    if client is None:
        return {
            "success": False,
            "error": "Tavily API key is missing."
        }

    try:
        response = client.search(
            query=query,
            search_depth="basic",
            topic="general",
            max_results=max_results,
            include_answer=True
        )

        results = []

        for item in response.get("results", []):
            results.append({
                "title": item.get("title", ""),
                "content": item.get("content", ""),
                "url": item.get("url", "")
            })

        return {
            "success": True,
            "answer": response.get("answer", ""),
            "results": results
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def format_search_context(search_data):
    """
    Convert search results into context for Qwen.
    """

    if not search_data.get("success"):
        return ""

    context = "LIVE WEB SEARCH RESULTS:\n\n"

    for index, item in enumerate(
        search_data.get("results", []), start=1
    ):
        context += f"""
Source {index}:
Title: {item['title']}
Information: {item['content']}
URL: {item['url']}

"""

    return context
