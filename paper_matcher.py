
import numpy as np
from openai import OpenAI


def rank_papers(query, papers, api_key, top_k=20):
    """
    Rank research papers using OpenAI embeddings
    and cosine similarity.

    Parameters:
        query: User's research question
        papers: List of papers retrieved from OpenAlex
        api_key: OpenAI API key
        top_k: Number of recommended papers

    Returns:
        Papers sorted by semantic similarity.
    """

    if not query or not query.strip():
        raise ValueError("Research query cannot be empty.")

    if not papers:
        return []

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    # Prepare research paper text
    paper_texts = []

    for paper in papers:

        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""

        # Use title even if abstract is unavailable
        text = f"Title: {title}\nAbstract: {abstract}"

        paper_texts.append(text[:6000])

    # Combine query and paper texts
    inputs = [query.strip()] + paper_texts

    # Generate embeddings using OpenAI
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=inputs
    )

    # Preserve original input order
    embeddings = sorted(
        response.data,
        key=lambda item: item.index
    )

    vectors = np.array(
        [item.embedding for item in embeddings],
        dtype=np.float32
    )

    # Separate query and paper embeddings
    query_vector = vectors[0]
    paper_vectors = vectors[1:]

    # Calculate cosine similarity
    query_norm = np.linalg.norm(query_vector)
    paper_norms = np.linalg.norm(
        paper_vectors,
        axis=1
    )

    similarities = (
        paper_vectors @ query_vector
    ) / (
        paper_norms * query_norm + 1e-10
    )

    # Attach similarity scores to papers
    ranked_papers = []

    for paper, score in zip(papers, similarities):

        result = paper.copy()

        result["similarity"] = float(score)

        ranked_papers.append(result)

    # Sort by highest similarity
    ranked_papers.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    return ranked_papers[:top_k]
