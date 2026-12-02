
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def rank_papers(query, papers, top_k=20):

    if not papers:
        return []

    df = pd.DataFrame(papers).copy()

    if "title" not in df.columns:
        df["title"] = ""

    if "abstract" not in df.columns:
        df["abstract"] = ""

    df["title"] = df["title"].fillna("").astype(str)
    df["abstract"] = df["abstract"].fillna("").astype(str)

    df["combined_text"] = (
        df["title"] + " " + df["abstract"]
    ).str.strip()

    df = df[df["combined_text"] != ""].copy()

    if df.empty:
        return []

    if not query or not query.strip():
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000
    )

    paper_vectors = vectorizer.fit_transform(
        df["combined_text"]
    )

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        paper_vectors
    ).flatten()

    df["similarity"] = scores

    df = df.sort_values(
        by="similarity",
        ascending=False
    )

    df = df.head(top_k)

    return df.drop(
        columns=["combined_text"],
        errors="ignore"
    ).to_dict("records")
