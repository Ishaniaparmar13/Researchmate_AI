
import os
import time
import requests
import pandas as pd
import streamlit as st

from paper_matcher import rank_papers


# =====================================================
# 1. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 ResearchMate AI")
st.subheader("AI-Powered Research Paper Recommendation System")

st.write(
    "Discover scholarly research papers using OpenAlex "
    "and rank them using OpenAI semantic embeddings."
)


# =====================================================
# 2. API KEY CONFIGURATION
# =====================================================

def get_openai_api_key():
    """Read API key safely from Streamlit Secrets or environment."""

    try:
        key = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        key = ""

    return key or os.getenv("OPENAI_API_KEY", "")


# =====================================================
# 3. RECONSTRUCT OPENALEX ABSTRACT
# =====================================================

def reconstruct_abstract(inverted_index):

    if not inverted_index:
        return ""

    positions = {}

    for word, indexes in inverted_index.items():
        for index in indexes:
            positions[index] = word

    return " ".join(
        positions[i] for i in sorted(positions)
    )


# =====================================================
# 4. FETCH PAPERS FROM OPENALEX
# =====================================================

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openalex_papers(
    query,
    per_page=50,
    year_from=None,
    year_to=None
):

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

    # Retry rate limits and temporary server errors.

    retry_status_codes = {429, 500, 502, 503, 504}

    for attempt in range(5):

        try:
            response = requests.get(
                url,
                params=params,
                headers={
                    "User-Agent": "ResearchMateAI/2.0"
                },
                timeout=40
            )

        except requests.RequestException:

            if attempt == 4:
                raise

            time.sleep(min(2 ** attempt, 16))
            continue

        if response.status_code in retry_status_codes:

            if attempt == 4:
                response.raise_for_status()

            retry_after = response.headers.get(
                "Retry-After"
            )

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

            time.sleep(wait_seconds)
            continue

        response.raise_for_status()

        results = response.json().get("results", [])

        papers = []

        for item in results:

            title = item.get("title") or "Title unavailable"

            abstract = reconstruct_abstract(
                item.get("abstract_inverted_index")
            )

            authorships = item.get("authorships") or []

            authors = []

            for auth in authorships[:8]:

                author_name = (
                    auth.get("author") or {}
                ).get("display_name")

                if author_name:
                    authors.append(author_name)

            doi = item.get("doi")

            location = item.get("primary_location") or {}

            source_name = (
                location.get("source") or {}
            ).get("display_name")

            landing_page = location.get("landing_page_url")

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

                "paper_url": (
                    doi or landing_page or item.get("id")
                ),

                "journal": source_name or "Source unavailable",

                "citations": item.get("cited_by_count", 0),

                "type": item.get("type", "unknown")

            })

        return papers

    return []


# =====================================================
# 5. SEARCH SETTINGS
# =====================================================

with st.sidebar:

    st.header("⚙️ Search Settings")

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

    st.caption("Paper retrieval: OpenAlex")
    st.caption("Semantic embeddings: OpenAI")
    st.caption("Embedding model: text-embedding-3-small")


# =====================================================
# 6. RESEARCH QUESTION INPUT
# =====================================================

query = st.text_area(
    "🔍 Enter your research topic or question",

    placeholder=(
        "Example: Relationship between PM2.5 exposure, "
        "oxidative stress and urinary 8-OHdG levels"
    ),

    height=110
)

search_clicked = st.button(
    "🔎 Find Recommended Research Papers",
    type="primary",
    use_container_width=True
)


# =====================================================
# 7. SEARCH AND RANK PAPERS
# =====================================================

if search_clicked:

    # Clear previous search results before a new search.

    st.session_state.pop("ranked_papers", None)
    st.session_state.pop("last_query", None)
    st.session_state.pop("retrieved_count", None)
    st.session_state.pop("search_error", None)
    st.session_state.pop("search_message", None)

    if not query.strip():

        st.warning("Please enter a research question.")

    else:

        api_key = get_openai_api_key()

        if not api_key:

            st.error(
                "OPENAI_API_KEY is missing. "
                "Configure it in Streamlit Cloud Secrets."
            )

        else:

            try:

                # STEP 1: Retrieve actual research papers.

                with st.spinner(
                    "Step 1/2: Searching OpenAlex..."
                ):

                    papers = fetch_openalex_papers(
                        query.strip(),
                        number,
                        year_from,
                        year_to
                    )

                st.session_state["retrieved_count"] = len(papers)

                if not papers:

                    st.session_state["search_message"] = (
                        "No research papers found. "
                        "Try a broader search query."
                    )

                else:

                    # STEP 2: Semantic matching with OpenAI.

                    with st.spinner(
                        "Step 2/2: Matching papers using OpenAI..."
                    ):

                        ranked = rank_papers(
                            query=query.strip(),
                            papers=papers,
                            api_key=api_key,
                            top_k=20
                        )

                    st.session_state["ranked_papers"] = ranked

                    st.session_state["last_query"] = query.strip()

                    if not ranked:

                        st.session_state["search_message"] = (
                            "No papers could be ranked."
                        )

            except requests.RequestException as exc:

                st.session_state["search_error"] = (
                    f"OpenAlex API error: {exc}"
                )

            except Exception as exc:

                st.session_state["search_error"] = (
                    f"ResearchMate AI error: {exc}"
                )


# =====================================================
# 8. DISPLAY SEARCH STATUS
# =====================================================

if st.session_state.get("search_error"):

    st.error(st.session_state["search_error"])

if st.session_state.get("search_message"):

    st.info(st.session_state["search_message"])


# =====================================================
# 9. DISPLAY RECOMMENDED PAPERS
# =====================================================

if "ranked_papers" in st.session_state:

    ranked = st.session_state["ranked_papers"]

    st.divider()

    st.markdown(
        f"### 📚 Recommendations for: "
        f"*{st.session_state['last_query']}*"
    )

    st.caption(
        f"OpenAlex retrieved "
        f"{st.session_state['retrieved_count']} records. "
        f"OpenAI ranked the papers by semantic similarity."
    )

    if ranked:

        for i, paper in enumerate(ranked, start=1):

            with st.container(border=True):

                col1, col2 = st.columns([5, 1])

                with col1:

                    st.markdown(
                        f"**{i}. {paper.get('title', 'Title unavailable')}**"
                    )

                    st.caption(
                        f"{paper.get('authors', 'Authors unavailable')} · "
                        f"{paper.get('year') or 'Year unavailable'} · "
                        f"{paper.get('journal', 'Source unavailable')}"
                    )

                with col2:

                    similarity = paper.get("similarity", 0.0)

                    st.metric(
                        "Cosine Similarity",
                        f"{similarity:.3f}"
                    )

                with st.expander(
                    "Read abstract and publication details"
                ):

                    st.write(
                        paper.get("abstract")
                        or "Abstract unavailable."
                    )

                    st.write(
                        f"**Publication type:** "
                        f"{paper.get('type', 'unknown')}"
                    )

                    st.write(
                        f"**Citation count:** "
                        f"{paper.get('citations', 0)}"
                    )

                    st.write(
                        f"**DOI:** "
                        f"{paper.get('doi') or 'Unavailable'}"
                    )

                    if paper.get("paper_url"):

                        st.markdown(
                            f"[Open original research record]"
                            f"({paper['paper_url']})"
                        )

        # EXPORT RESULTS

        export_df = pd.DataFrame(ranked)

        csv = export_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Recommendations as CSV",
            data=csv,
            file_name="researchmate_recommendations.csv",
            mime="text/csv"
        )


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.caption(
    "ResearchMate AI is a research discovery and ranking tool. "
    "Cosine similarity measures textual similarity, not "
    "scientific quality, research validity or probability "
    "of relevance. Always verify findings against original papers."
)
