from langchain.tools import tool
import re
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from rich import print
from dotenv import load_dotenv

load_dotenv()
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def search_tavily(query: str) -> str:
    """
    Search the web for recent and reliable information on a topic . Returns Titles, URLs and snippits, do not include score.
    """
    tavily_results = tavily.search(query=query,max_results=5)
    out=[]

    for r in tavily_results['results']:
        out.append(f"Title : {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}")
    return "\n".join(out)


@tool
def scrape_website(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        response = requests.get(url,timeout=8,headers={"User-Agent":"Mozilla/5.0"})
        soup = BeautifulSoup(response.text,"html.parser")
        for tag in soup(['script','style','footer','nav']):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Error scraping website: {e}"

