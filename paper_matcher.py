
import numpy as np
from openai import OpenAI


# --------------------------------------------------
# 1. OPENAI EMBEDDING CONFIGURATION
# --------------------------------------------------

EMBEDDING_MODEL = "text-embedding-3-small"

BATCH_SIZE = 64


# --------------------------------------------------
# 2. RANK PAPERS USING SEMANTIC SIMILARITY
# --------------------------------------------------

def rank_papers(
    query,
    papers,
    api_key,
    top_k=20
):
    """
    Rank research papers using OpenAI embeddings
    and cosine similarity.

    Parameters
    ----------
    query : str
        User's research topic or question.

    papers : list
        Papers retrieved from OpenAlex.

    api_key : str
        OpenAI API key.

    top_k : int
        Number of recommended papers.

    Returns
    -------
    list
        Papers sorted by descending semantic similarity.
    """

    # Validate research query.
    if not query or not query.strip():

        raise ValueError(
            "Research query cannot be empty."
        )

    # Validate API key.
    if not api_key:

        raise ValueError(
            "OpenAI API key is missing."
        )

    if not papers:
        return []

    # Keep papers with at least a title or abstract.
    usable_papers = []

    paper_texts = []

    for paper in papers:

        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""

        if not title.strip() and not abstract.strip():
            continue

        text = (
            f"Title: {title}\n"
            f"Abstract: {abstract}"
        )

        usable_papers.append(paper)

        # Limit the text sent for each paper.
        paper_texts.append(text[:6000])

    if not usable_papers:
        return []

    # Initialize OpenAI client.
    client = OpenAI(
        api_key=api_key,
        timeout=60.0,
        max_retries=2
    )

    # --------------------------------------------------
    # 3. GENERATE QUERY EMBEDDING
    # --------------------------------------------------

    query_response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query.strip()]
    )

    query_vector = np.array(
        query_response.data[0].embedding,
        dtype=np.float32
    )

    # --------------------------------------------------
    # 4. GENERATE PAPER EMBEDDINGS IN BATCHES
    # --------------------------------------------------

    paper_vectors = []

    for start in range(
        0,
        len(paper_texts),
        BATCH_SIZE
    ):

        batch = paper_texts[
            start:start + BATCH_SIZE
        ]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )

        # Preserve the original input order.
        ordered_data = sorted(
            response.data,
            key=lambda item: item.index
        )

        batch_vectors = [
            item.embedding
            for item in ordered_data
        ]

        paper_vectors.extend(batch_vectors)

    paper_vectors = np.array(
        paper_vectors,
        dtype=np.float32
    )

    # --------------------------------------------------
    # 5. CALCULATE COSINE SIMILARITY
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 6. ATTACH SIMILARITY SCORES
    # --------------------------------------------------

    ranked_papers = []

    for paper, score in zip(
        usable_papers,
        similarities
    ):

        result = paper.copy()

        result["similarity"] = float(score)

        ranked_papers.append(result)

    # --------------------------------------------------
    # 7. SORT PAPERS BY RELEVANCE
    # --------------------------------------------------

    ranked_papers.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    # Return top recommendations.
    return ranked_papers[:max(1, int(top_k))]
