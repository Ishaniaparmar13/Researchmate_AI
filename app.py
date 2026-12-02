import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="ResearchMate AI", page_icon="📚", layout="wide")

st.title("📚 ResearchMate AI")
st.subheader("AI-powered Research Paper Recommendation System")
st.write("Enter a research topic or question to discover relevant scholarly papers.")

@st.cache_resource
def load_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def reconstruct_abstract(inverted_index):
    if not inverted_index:
        return ""
    positions = {}
    for word, indexes in inverted_index.items():
        for index in indexes:
            positions[index] = word
    return " ".join(positions[i] for i in sorted(positions))

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openalex_papers(query, per_page=50, year_from=None, year_to=None):
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per-page": min(max(int(per_page), 10), 100),
        "sort": "relevance_score:desc",
        "select": "id,doi,title,publication_year,authorships,abstract_inverted_index,primary_location,cited_by_count,type"
    }

    filters = []
    if year_from:
        filters.append(f"from_publication_date:{int(year_from)}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{int(year_to)}-12-31")
    if filters:
        params["filter"] = ",".join(filters)

    # Retry temporary OpenAlex rate limits (HTTP 429).
    for attempt in range(5):
        response = requests.get(
            url,
            params=params,
            headers={"User-Agent": "ResearchMateAI/1.0 (research paper discovery app)"},
            timeout=40
        )

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            try:
                wait_seconds = float(retry_after) if retry_after else min(2 ** (attempt + 1), 30)
            except (TypeError, ValueError):
                wait_seconds = min(2 ** (attempt + 1), 30)

            if attempt == 4:
                raise requests.HTTPError(
                    "OpenAlex is still rate-limiting requests. Please wait a little and try again.",
                    response=response
                )

            time.sleep(wait_seconds)
            continue

        response.raise_for_status()
        results = response.json().get("results", [])

        papers = []
        for item in results:
            title = item.get("title") or "Title unavailable"
            abstract = reconstruct_abstract(item.get("abstract_inverted_index"))
            authorships = item.get("authorships") or []
            authors = []
            for auth in authorships[:8]:
                name = (auth.get("author") or {}).get("display_name")
                if name:
                    authors.append(name)

            doi = item.get("doi")
            location = item.get("primary_location") or {}
            source_name = (location.get("source") or {}).get("display_name")
            landing = location.get("landing_page_url")

            papers.append({
                "title": title,
                "authors": ", ".join(authors) if authors else "Authors unavailable",
                "year": item.get("publication_year"),
                "abstract": abstract,
                "doi": doi,
                "paper_url": doi if doi else (landing or item.get("id")),
                "journal": source_name or "Source unavailable",
                "citations": item.get("cited_by_count", 0),
                "type": item.get("type", "unknown")
            })

        return papers

    return []

@st.cache_resource
def get_model():
    return load_model()

def rank_papers(query, papers):
    usable = [p for p in papers if p["abstract"].strip()]
    if not usable:
        return []
    model = get_model()
    texts = [query] + [
        (p["title"] + ". " + p["abstract"])[:6000] for p in usable
    ]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    scores = cosine_similarity(embeddings[0:1], embeddings[1:]).flatten()
    for paper, score in zip(usable, scores):
        paper["similarity"] = float(score)
    return sorted(usable, key=lambda x: x["similarity"], reverse=True)

with st.sidebar:
    st.header("Search settings")
    number = st.slider("Number of papers to retrieve", 10, 100, 50, 10)
    current_year = pd.Timestamp.now().year
    year_filter = st.checkbox("Filter by publication year")
    year_from, year_to = None, None
    if year_filter:
        year_from, year_to = st.slider(
            "Publication year range",
            min_value=1990, max_value=current_year,
            value=(2018, current_year)
        )
    st.caption("Sources: OpenAlex scholarly works database")

query = st.text_area(
    "Research topic / research question",
    placeholder="Example: Role of vitamin C and oxidative stress in skin cancer",
    height=100
)
search_clicked = st.button("🔎 Find recommended papers", type="primary", use_container_width=True)

if search_clicked:
    if not query.strip():
        st.warning("Please enter a research topic first.")
    else:
        with st.spinner("Searching OpenAlex and ranking papers with AI..."):
            try:
                papers = fetch_openalex_papers(
                    query.strip(), number, year_from, year_to
                )
                ranked = rank_papers(query.strip(), papers)
                st.session_state["ranked_papers"] = ranked
                st.session_state["last_query"] = query.strip()
                st.session_state["retrieved_count"] = len(papers)
            except requests.RequestException as exc:
                st.error(f"Could not retrieve papers from OpenAlex: {exc}")
            except Exception as exc:
                st.error(f"Something went wrong: {exc}")

if "ranked_papers" in st.session_state:
    ranked = st.session_state["ranked_papers"]
    st.divider()
    st.markdown(f"### Recommendations for: *{st.session_state['last_query']}*")
    st.caption(
        f"Retrieved {st.session_state['retrieved_count']} records. "
        f"{len(ranked)} records had abstracts and could be semantically ranked."
    )
    if not ranked:
        st.info("No records with abstracts were found. Try a broader topic.")
    else:
        for i, paper in enumerate(ranked[:20], start=1):
            with st.container(border=True):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.markdown(f"**{i}. {paper['title']}**")
                    st.caption(
                        f"{paper['authors']} · {paper['year'] or 'Year unavailable'} · "
                        f"{paper['journal']}"
                    )
                with col2:
                    st.metric("Similarity", f"{paper['similarity'] * 100:.1f}%")
                st.write(paper["abstract"] or "Abstract unavailable.")
                st.caption(
                    f"Type: {paper['type']} | Citations: {paper['citations']}"
                )
                if paper["doi"]:
                    st.markdown(f"[Open DOI]({paper['doi']})")
                elif paper["paper_url"]:
                    st.markdown(f"[Open record]({paper['paper_url']})")

        export_df = pd.DataFrame(ranked)
        csv = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download recommendations as CSV",
            data=csv,
            file_name="researchmate_recommendations.csv",
            mime="text/csv"
        )

st.divider()
st.caption(
    "ResearchMate AI is a discovery and ranking aid, not a substitute for "
    "systematic literature searching or critical appraisal. Similarity scores "
    "measure text similarity; they are not measures of research quality."
)
