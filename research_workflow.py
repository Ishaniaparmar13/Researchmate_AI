"""LangChain tools + LangGraph workflow for ResearchMate AI.

This workflow does not require an LLM or a paid API key. It uses deterministic
OpenAlex retrieval, TF-IDF ranking, and metadata-based evidence summaries.
"""

from typing import Any, TypedDict
import time

import requests
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END

from paper_matcher import rank_papers

OPENALEX_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""
    positions = {}
    for word, indexes in inverted_index.items():
        for index in indexes:
            positions[index] = word
    return " ".join(positions[i] for i in sorted(positions))


@tool
def search_openalex_papers(
    query: str,
    per_page: int = 50,
    year_from: int | None = None,
    year_to: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve scholarly works matching a research query from OpenAlex."""
    if not query or not query.strip():
        return []

    params: dict[str, Any] = {
        "search": query.strip(),
        "per-page": min(max(int(per_page), 10), 100),
        "sort": "relevance_score:desc",
        "select": (
            "id,doi,title,publication_year,authorships,"
            "abstract_inverted_index,primary_location,cited_by_count,type"
        ),
    }
    filters = []
    if year_from is not None:
        filters.append(f"from_publication_date:{int(year_from)}-01-01")
    if year_to is not None:
        filters.append(f"to_publication_date:{int(year_to)}-12-31")
    if filters:
        params["filter"] = ",".join(filters)

    response = None
    for attempt in range(5):
        response = requests.get(
            OPENALEX_URL,
            params=params,
            headers={"User-Agent": "ResearchMateAI/3.0"},
            timeout=40,
        )
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            try:
                wait_seconds = float(retry_after) if retry_after else min(2 ** (attempt + 1), 30)
            except (TypeError, ValueError):
                wait_seconds = min(2 ** (attempt + 1), 30)
            if attempt == 4:
                response.raise_for_status()
            time.sleep(wait_seconds)
            continue
        response.raise_for_status()
        break

    results = response.json().get("results", []) if response is not None else []
    papers = []
    for item in results:
        authors = []
        for authorship in (item.get("authorships") or [])[:8]:
            name = (authorship.get("author") or {}).get("display_name")
            if name:
                authors.append(name)

        location = item.get("primary_location") or {}
        source_name = (location.get("source") or {}).get("display_name")
        doi = item.get("doi")
        landing = location.get("landing_page_url")
        papers.append({
            "title": item.get("title") or "Title unavailable",
            "authors": ", ".join(authors) if authors else "Authors unavailable",
            "year": item.get("publication_year"),
            "abstract": reconstruct_abstract(item.get("abstract_inverted_index")),
            "doi": doi,
            "paper_url": doi or landing or item.get("id"),
            "journal": source_name or "Source unavailable",
            "citations": item.get("cited_by_count", 0),
            "type": item.get("type", "unknown"),
        })
    return papers


@tool
def rank_research_papers(
    query: str,
    papers: list[dict[str, Any]],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Rank retrieved papers against the research question using TF-IDF cosine similarity."""
    return rank_papers(query=query, papers=papers, top_k=top_k)


@tool
def create_evidence_overview(papers: list[dict[str, Any]]) -> dict[str, Any]:
    """Create a descriptive overview from paper metadata; does not infer scientific conclusions."""
    if not papers:
        return {
            "paper_count": 0,
            "year_range": "Unavailable",
            "total_citations": 0,
            "with_abstract": 0,
            "with_doi": 0,
            "note": "No papers were available for analysis.",
        }

    years = [p.get("year") for p in papers if isinstance(p.get("year"), int)]
    citations = [p.get("citations", 0) or 0 for p in papers]
    return {
        "paper_count": len(papers),
        "year_range": f"{min(years)}–{max(years)}" if years else "Unavailable",
        "total_citations": int(sum(citations)),
        "with_abstract": sum(bool((p.get("abstract") or "").strip()) for p in papers),
        "with_doi": sum(bool(p.get("doi")) for p in papers),
        "note": (
            "This overview describes retrieved metadata only. Citation counts do not measure "
            "study quality, and textual similarity does not establish scientific validity."
        ),
    }


class ResearchState(TypedDict, total=False):
    query: str
    per_page: int
    year_from: int | None
    year_to: int | None
    top_k: int
    papers: list[dict[str, Any]]
    ranked_papers: list[dict[str, Any]]
    evidence_overview: dict[str, Any]
    workflow_steps: list[str]
    error: str


def retrieve_node(state: ResearchState) -> dict:
    papers = search_openalex_papers.invoke({
        "query": state["query"],
        "per_page": state.get("per_page", 50),
        "year_from": state.get("year_from"),
        "year_to": state.get("year_to"),
    })
    return {"papers": papers, "workflow_steps": ["1. Retrieve papers with LangChain tool + OpenAlex"]}


def rank_node(state: ResearchState) -> dict:
    ranked = rank_research_papers.invoke({
        "query": state["query"],
        "papers": state.get("papers", []),
        "top_k": state.get("top_k", 20),
    })
    steps = list(state.get("workflow_steps", []))
    steps.append("2. Rank papers with LangChain tool + TF-IDF cosine similarity")
    return {"ranked_papers": ranked, "workflow_steps": steps}


def overview_node(state: ResearchState) -> dict:
    overview = create_evidence_overview.invoke({"papers": state.get("ranked_papers", [])})
    steps = list(state.get("workflow_steps", []))
    steps.append("3. Create descriptive evidence overview with LangChain tool")
    return {"evidence_overview": overview, "workflow_steps": steps}


def build_research_graph():
    """Build and compile the LangGraph state machine."""
    graph = StateGraph(ResearchState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rank", rank_node)
    graph.add_node("overview", overview_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "rank")
    graph.add_edge("rank", "overview")
    graph.add_edge("overview", END)
    return graph.compile()


research_graph = build_research_graph()


def run_research_workflow(
    query: str,
    per_page: int = 50,
    year_from: int | None = None,
    year_to: int | None = None,
    top_k: int = 20,
) -> dict[str, Any]:
    """Run the LangGraph workflow and return its final state."""
    return research_graph.invoke({
        "query": query,
        "per_page": per_page,
        "year_from": year_from,
        "year_to": year_to,
        "top_k": top_k,
        "workflow_steps": [],
    })
