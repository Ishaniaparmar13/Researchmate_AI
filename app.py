import streamlit as st
import pandas as pd
import requests

from research_workflow import run_research_workflow

st.set_page_config(page_title="ResearchMate AI", page_icon="📚", layout="wide")
st.title("📚 ResearchMate AI")
st.subheader("Research Paper Recommendation System")
st.write(
    "Discover and rank scholarly papers with OpenAlex, LangChain, LangGraph, "
    "TF-IDF and cosine similarity — without a paid LLM API key."
)

with st.sidebar:
    st.header("⚙️ Search Settings")
    number = st.slider("Number of papers to retrieve", 10, 100, 50, 10)
    current_year = pd.Timestamp.now().year
    year_filter = st.checkbox("Filter by publication year")
    year_from = year_to = None
    if year_filter:
        year_from, year_to = st.slider(
            "Publication year range", 1990, current_year, (2018, current_year)
        )
    st.divider()
    st.caption("Retrieval: OpenAlex API")
    st.caption("Orchestration: LangGraph StateGraph")
    st.caption("Tools: LangChain @tool")
    st.caption("Ranking: TF-IDF + cosine similarity")

query = st.text_area(
    "🔍 Research topic / research question",
    placeholder=(
        "Example: Relationship between air pollution, oxidative stress "
        "and urinary 8-OHdG levels"
    ),
    height=110,
)
search_clicked = st.button(
    "Find Recommended Research Papers", type="primary", use_container_width=True
)

if search_clicked:
    st.session_state.pop("research_result", None)
    st.session_state.pop("search_error", None)
    if not query.strip():
        st.warning("Please enter a research topic first.")
    else:
        try:
            with st.spinner("LangGraph is running: retrieve → rank → analyze..."):
                result = run_research_workflow(
                    query=query.strip(),
                    per_page=number,
                    year_from=year_from,
                    year_to=year_to,
                    top_k=20,
                )
            st.session_state["research_result"] = result
            st.session_state["last_query"] = query.strip()
        except requests.RequestException as exc:
            st.session_state["search_error"] = f"OpenAlex retrieval error: {exc}"
        except Exception as exc:
            st.session_state["search_error"] = f"Application error: {exc}"

if st.session_state.get("search_error"):
    st.error(st.session_state["search_error"])

if "research_result" in st.session_state:
    result = st.session_state["research_result"]
    ranked = result.get("ranked_papers", [])
    overview = result.get("evidence_overview", {})

    st.divider()
    st.markdown(f"### 📚 Recommendations for: *{st.session_state['last_query']}*")

    st.markdown("#### ⚙️ LangGraph workflow execution")
    for step in result.get("workflow_steps", []):
        st.write(f"✅ {step}")

    if overview:
        st.markdown("#### 📊 Evidence overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ranked papers", overview.get("paper_count", 0))
        c2.metric("Publication years", overview.get("year_range", "Unavailable"))
        c3.metric("Papers with abstracts", overview.get("with_abstract", 0))
        c4.metric("Papers with DOI", overview.get("with_doi", 0))
        st.caption(overview.get("note", ""))

    if not result.get("papers"):
        st.warning("No research papers found. Try another research topic.")
    elif not ranked:
        st.info("Papers were retrieved, but none could be ranked. Try a broader topic.")
    else:
        st.caption(
            f"Retrieved {len(result.get('papers', []))} papers from OpenAlex. "
            "The recommendations are ranked by textual similarity, not scientific quality."
        )
        for i, paper in enumerate(ranked, start=1):
            with st.container(border=True):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.markdown(f"**{i}. {paper.get('title', 'Title unavailable')}**")
                    st.caption(
                        f"{paper.get('authors', 'Authors unavailable')} · "
                        f"{paper.get('year') or 'Year unavailable'} · "
                        f"{paper.get('journal', 'Source unavailable')}"
                    )
                with col2:
                    st.metric("Similarity", f"{paper.get('similarity', 0):.3f}")
                with st.expander("Read abstract and paper details"):
                    st.write(paper.get("abstract") or "Abstract unavailable.")
                    st.write(f"**Publication type:** {paper.get('type', 'unknown')}")
                    st.write(f"**Citations:** {paper.get('citations', 0)}")
                    st.write(f"**DOI:** {paper.get('doi') or 'Unavailable'}")
                    if paper.get("paper_url"):
                        st.markdown(f"[Open research paper]({paper['paper_url']})")

        export_df = pd.DataFrame(ranked)
        csv_data = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Recommendations as CSV",
            data=csv_data,
            file_name="researchmate_recommendations.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "ResearchMate AI uses LangChain tools and a LangGraph StateGraph to orchestrate "
    "OpenAlex retrieval, TF-IDF ranking and metadata analysis. It does not use an LLM; "
    "similarity scores do not establish scientific quality or validity."
)
