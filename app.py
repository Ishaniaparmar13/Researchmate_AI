
import os
import time

import pandas as pd
import requests
import streamlit as st

from paper_matcher import rank_papers


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 ResearchMate AI")
st.subheader("AI-powered Research Paper Recommendation System")

st.write(
    "Enter a research topic or question to discover "
    "relevant scholarly papers ranked using AI embeddings."
)


# --------------------------------------------------
# 2. OPENAI API KEY
# --------------------------------------------------

def get_openai_api_key():
    """Read the API key from Streamlit Secrets or environment."""

    try:
        api_key = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        api_key = ""

    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY", "")

    return api_key.strip() if api_key else ""


OPENAI_API_KEY = get_openai_api_key()


# --------------------------------------------------
# 3. RECONSTRUCT ABSTRACT FROM OPENALEX
# --------------------------------------------------

def reconstruct_abstract(inverted_index):
    """Convert OpenAlex inverted abstract index into text."""

    if not inverted_index:
        return ""

    positions = {}

    for word, indexes in inverted_index.items():
        for index in indexes:
            positions[index] = word

    return " ".join(
        positions[index]
        for index in sorted(positions)
    )


# --------------------------------------------------
# 4. FETCH PAPERS FROM OPENALEX
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openalex_papers(
    query,
    per_page=50,
    year_from=None,
    year_to=None
):
    """Retrieve research papers from the OpenAlex API."""

    url = "https://api.openalex.org/works"

    params = {
        "search": query,
        "per-page": min(max(int(per_page), 10), 100),
        "sort": "relevance_score:desc",
        "select": (
            "id,doi,title,publication_year,authorships,"
            "abstract_inverted_index,primary_location,"
            "cited_by_count,type"
        )
    }

    filters = []

    if year_from is not None:
        filters.append(
            f"from_publication_date:{int(year_from)}-01-01"
        )

    if year_to is not None:
        filters.append(
            f"to_publication_date:{int(year_to)}-12-31"
        )

    if filters:
        params["filter"] = ",".join(filters)

    headers = {
        "User-Agent": "ResearchMateAI/1.0"
    }

    response = None

    # Retry temporary errors and rate limits.
    for attempt in range(5):

        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=40
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")

                try:
                    wait_seconds = (
                        float(retry_after)
                        if retry_after
                        else min(2 ** (attempt + 1), 30)
                    )
                except (TypeError, ValueError):
                    wait_seconds = min(
                        2 ** (attempt + 1), 30
                    )

                if attempt == 4:
                    response.raise_for_status()

                time.sleep(wait_seconds)
                continue

            if response.status_code in (500, 502, 503, 504):
                if attempt == 4:
                    response.raise_for_status()

                time.sleep(min(2 ** attempt, 15))
                continue

            response.raise_for_status()
            break

        except requests.RequestException:
            if attempt == 4:
                raise

            time.sleep(min(2 ** attempt, 15))

    if response is None:
        raise requests.RequestException(
            "Could not connect to OpenAlex."
        )

    results = response.json().get("results", [])

    papers = []

    for item in results:

        title = item.get("title") or "Title unavailable"

        abstract = reconstruct_abstract(
            item.get("abstract_inverted_index")
        )

        # Extract authors.
        authorships = item.get("authorships") or []

        authors = []

        for author in authorships[:8]:

            author_name = (
                author.get("author") or {}
            ).get("display_name")

            if author_name:
                authors.append(author_name)

        # Extract DOI and publication information.
        doi = item.get("doi")

        location = item.get("primary_location") or {}

        source_name = (
            location.get("source") or {}
        ).get("display_name")

        landing_page = location.get("landing_page_url")

        paper_url = (
            doi
            if doi
            else landing_page or item.get("id")
        )

        papers.append({
            "title": title,
            "authors": (
                ", ".join(authors)
                if authors
                else "Authors unavailable"
            ),
            "year": item.get("publication_year"),
            "abstract": abstract,
            "doi": doi,
            "paper_url": paper_url,
            "journal": source_name or "Source unavailable",
            "citations": item.get("cited_by_count", 0),
            "type": item.get("type", "unknown")
        })

    return papers


# --------------------------------------------------
# 5. SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Search settings")

    number = st.slider(
        "Number of papers to retrieve",
        min_value=10,
        max_value=100,
        value=50,
        step=10
    )

    current_year = pd.Timestamp.now().year

    year_filter = st.checkbox(
        "Filter by publication year"
    )

    year_from = None
    year_to = None

    if year_filter:

        year_from, year_to = st.slider(
            "Publication year range",
            min_value=1990,
            max_value=current_year,
            value=(2018, current_year)
        )

    st.divider()

    st.caption(
        "Paper source: OpenAlex"
    )

    st.caption(
        "Ranking model: OpenAI text-embedding-3-small"
    )

    if OPENAI_API_KEY:
        st.success("OpenAI API key configured")
    else:
        st.warning("OpenAI API key not configured")


# --------------------------------------------------
# 6. RESEARCH QUERY INPUT
# --------------------------------------------------

query = st.text_area(
    "Research topic / research question",
    placeholder=(
        "Example: Role of air pollution in oxidative "
        "DNA damage and urinary 8-OHdG levels"
    ),
    height=110
)

search_clicked = st.button(
    "🔎 Find recommended papers",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# 7. SEARCH AND RANK PAPERS
# --------------------------------------------------

if search_clicked:

    # Clear previous results before a new search.
    st.session_state.pop("ranked_papers", None)
    st.session_state.pop("last_query", None)
    st.session_state.pop("retrieved_count", None)

    if not query.strip():

        st.warning(
            "Please enter a research topic first."
        )

    elif not OPENAI_API_KEY:

        st.error(
            "OpenAI API key is missing. "
            "Please add OPENAI_API_KEY to Streamlit Secrets."
        )

    else:

        with st.spinner(
            "Retrieving papers from OpenAlex and ranking with OpenAI..."
        ):

            try:

                # Step 1: Retrieve papers.
                papers = fetch_openalex_papers(
                    query.strip(),
                    number,
                    year_from,
                    year_to
                )

                if not papers:

                    st.warning(
                        "No papers were found. "
                        "Try a broader research topic."
                    )

                else:

                    # Step 2: Rank using OpenAI embeddings.
                    ranked = rank_papers(
                        query=query.strip(),
                        papers=papers,
                        api_key=OPENAI_API_KEY,
                        top_k=20
                    )

                    # Step 3: Save results in session state.
                    st.session_state["ranked_papers"] = ranked

                    st.session_state["last_query"] = (
                        query.strip()
                    )

                    st.session_state["retrieved_count"] = (
                        len(papers)
                    )

            except requests.RequestException as exc:

                st.error(
                    f"Could not retrieve papers from OpenAlex: {exc}"
                )

            except Exception as exc:

                st.error(
                    f"An error occurred during paper retrieval "
                    f"or ranking: {exc}"
                )


# --------------------------------------------------
# 8. DISPLAY RECOMMENDED PAPERS
# --------------------------------------------------

if "ranked_papers" in st.session_state:

    ranked = st.session_state["ranked_papers"]

    st.divider()

    st.markdown(
        f"### 📑 Recommendations for: "
        f"*{st.session_state['last_query']}*"
    )

    st.caption(
        f"Retrieved {st.session_state['retrieved_count']} "
        f"records from OpenAlex. "
        f"{len(ranked)} records ranked using semantic similarity."
    )

    if not ranked:

        st.info(
            "No papers could be ranked. "
            "Try another research topic."
        )

    else:

        for index, paper in enumerate(ranked, start=1):

            with st.container(border=True):

                col1, col2 = st.columns([5, 1])

                with col1:

                    st.markdown(
                        f"**{index}. {paper['title']}**"
                    )

                    st.caption(
                        f"{paper['authors']} · "
                        f"{paper['year'] or 'Year unavailable'} · "
                        f"{paper['journal']}"
                    )

                with col2:

                    st.metric(
                        "Cosine similarity",
                        f"{paper['similarity']:.3f}"
                    )

                abstract = paper.get("abstract", "")

                if abstract:
                    st.write(abstract)
                else:
                    st.info("Abstract unavailable.")

                st.caption(
                    f"Type: {paper['type']} | "
                    f"Citations: {paper['citations']}"
                )

                if paper.get("doi"):

                    st.markdown(
                        f"[Open DOI]({paper['doi']})"
                    )

                elif paper.get("paper_url"):

                    st.markdown(
                        f"[Open paper record]({paper['paper_url']})"
                    )

        # --------------------------------------------------
        # 9. CSV EXPORT
        # --------------------------------------------------

        export_df = pd.DataFrame(ranked)

        csv_data = export_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download recommendations as CSV",
            data=csv_data,
            file_name="researchmate_recommendations.csv",
            mime="text/csv",
            use_container_width=True
        )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ResearchMate AI is a research discovery and ranking aid. "
    "Similarity scores measure textual semantic similarity; "
    "they do not measure scientific quality or prove that a "
    "paper supports a particular claim. Always critically "
    "evaluate the original research."
)
