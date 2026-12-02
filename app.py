
import streamlit as st
import requests
import pandas as pd
import numpy as np
import time

from paper_matcher import rank_papers


# --------------------------------------------------
# 1. STREAMLIT CONFIGURATION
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
    "relevant scholarly papers using OpenAI semantic matching."
)


# --------------------------------------------------
# 2. ABSTRACT RECONSTRUCTION
# --------------------------------------------------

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


# --------------------------------------------------
# 3. FETCH PAPERS FROM OPENALEX
# --------------------------------------------------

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

    # Retry temporary OpenAlex rate limits
    for attempt in range(5):

        response = requests.get(
            url,
            params=params,
            headers={
                "User-Agent": "ResearchMateAI/2.0"
            },
            timeout=40
        )

        if response.status_code == 429:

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

            if attempt == 4:
                raise requests.HTTPError(
                    "OpenAlex rate limit exceeded. "
                    "Please try again later.",
                    response=response
                )

            time.sleep(wait_seconds)
            continue

        response.raise_for_status()

        results = response.json().get(
            "results", []
        )

        papers = []

        for item in results:

            title = (
                item.get("title")
                or "Title unavailable"
            )

            abstract = reconstruct_abstract(
                item.get("abstract_inverted_index")
            )

            authorships = item.get("authorships") or []

            authors = []

            for auth in authorships[:8]:

                name = (
                    auth.get("author") or {}
                ).get("display_name")

                if name:
                    authors.append(name)

            doi = item.get("doi")

            location = (
                item.get("primary_location") or {}
            )

            source_name = (
                location.get("source") or {}
            ).get("display_name")

            landing = location.get(
                "landing_page_url"
            )

            papers.append({

                "title": title,

                "authors": (
                    ", ".join(authors)
                    if authors
                    else "Authors unavailable"
                ),

                "year": item.get(
                    "publication_year"
                ),

                "abstract": abstract,

                "doi": doi,

                "paper_url": (
                    doi
                    if doi
                    else (
                        landing
                        or item.get("id")
                    )
                ),

                "journal": (
                    source_name
                    or "Source unavailable"
                ),

                "citations": item.get(
                    "cited_by_count", 0
                ),

                "type": item.get(
                    "type", "unknown"
                )
            })

        return papers

    return []


# --------------------------------------------------
# 4. SIDEBAR SEARCH SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("Search Settings")

    number = st.slider(
        "Number of papers to retrieve",
        10,
        100,
        50,
        10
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

    st.caption(
        "Paper source: OpenAlex"
    )

    st.caption(
        "Semantic matching: OpenAI"
    )


# --------------------------------------------------
# 5. USER RESEARCH QUERY
# --------------------------------------------------

query = st.text_area(
    "Research topic / research question",

    placeholder=(
        "Example: Role of vitamin C and "
        "oxidative stress in skin cancer"
    ),

    height=100
)

search_clicked = st.button(
    "🔎 Find Recommended Papers",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# 6. OPENAI API CONFIGURATION
# --------------------------------------------------

api_key = st.secrets.get(
    "OPENAI_API_KEY", ""
)


# --------------------------------------------------
# 7. SEARCH AND SEMANTIC MATCHING
# --------------------------------------------------

if search_clicked:

    if not query.strip():

        st.warning(
            "Please enter a research topic first."
        )

    elif not api_key:

        st.error(
            "OPENAI_API_KEY is missing. "
            "Please configure it in Streamlit Secrets."
        )

    else:

        try:

            with st.spinner(
                "Retrieving papers from OpenAlex..."
            ):

                papers = fetch_openalex_papers(
                    query.strip(),
                    number,
                    year_from,
                    year_to
                )

            if not papers:

                st.warning(
                    "No research papers found. "
                    "Try another research topic."
                )

            else:

                with st.spinner(
                    "Generating OpenAI embeddings "
                    "and matching research papers..."
                ):

                    ranked = rank_papers(
                        query=query.strip(),

                        papers=papers,

                        api_key=api_key,

                        top_k=20
                    )

                st.session_state[
                    "ranked_papers"
                ] = ranked

                st.session_state[
                    "last_query"
                ] = query.strip()

                st.session_state[
                    "retrieved_count"
                ] = len(papers)

        except requests.RequestException as exc:

            st.error(
                f"OpenAlex retrieval error: {exc}"
            )

        except Exception as exc:

            st.error(
                f"Application error: {exc}"
            )


# --------------------------------------------------
# 8. DISPLAY RECOMMENDED PAPERS
# --------------------------------------------------

if "ranked_papers" in st.session_state:

    ranked = st.session_state[
        "ranked_papers"
    ]

    st.divider()

    st.markdown(
        f"### Recommendations for: "
        f"*{st.session_state['last_query']}*"
    )

    st.caption(
        f"Retrieved "
        f"{st.session_state['retrieved_count']} "
        f"papers from OpenAlex. "
        f"Ranked using OpenAI semantic similarity."
    )

    if not ranked:

        st.info(
            "No papers could be ranked. "
            "Try a broader research topic."
        )

    else:

        for i, paper in enumerate(
            ranked,
            start=1
        ):

            with st.container(border=True):

                col1, col2 = st.columns([5, 1])

                with col1:

                    st.markdown(
                        f"**{i}. {paper['title']}**"
                    )

                    st.caption(
                        f"{paper['authors']} · "
                        f"{paper['year'] or 'Year unavailable'} · "
                        f"{paper['journal']}"
                    )

                with col2:

                    st.metric(
                        "OpenAI Similarity",
                        f"{paper['similarity']:.3f}"
                    )

                st.write(
                    paper["abstract"]
                    or "Abstract unavailable."
                )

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
                        f"[Open paper record]"
                        f"({paper['paper_url']})"
                    )

        # CSV EXPORT

        export_df = pd.DataFrame(ranked)

        csv = export_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            "⬇️ Download Recommendations as CSV",

            data=csv,

            file_name=(
                "researchmate_recommendations.csv"
            ),

            mime="text/csv"
        )


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ResearchMate AI is a research discovery and "
    "recommendation tool. Similarity scores measure "
    "text similarity, not research quality, scientific "
    "validity or probability of relevance."
)
