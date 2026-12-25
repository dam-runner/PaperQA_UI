import os
import logging
import json
import time
from pathlib import Path

from dotenv import load_dotenv

import streamlit as st

from paperqa import Settings, ask

# ————————— Configuration —————————
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
papers_path = Path(os.path.expandvars(os.getenv("PAPERS_PATH", "papers/"))).expanduser()
PAPERS_PATH = str((ROOT / papers_path).resolve())

if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY in environment")
if not os.path.isdir(PAPERS_PATH):
    raise FileNotFoundError(f"PAPERS_PATH not found: {PAPERS_PATH}")

# ————————— Logging —————————

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
# Silence internals
logging.getLogger("paperqa").setLevel(logging.INFO)
logging.getLogger("lite.llm").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# ————————— Streamlit Setup —————————
st.set_page_config(page_title="PaperQA2 Chat", layout="wide")
st.title("📖 PaperQA2 Research Chat")

# ————————— Sidebar: Settings —————————
st.sidebar.header("Retrieval Settings")
PRESETS = ["high_quality", "fast", "wikicrow", "contracrow", "debug", "Custom"]
selected = st.sidebar.selectbox("Preset Profile", PRESETS)

def build_settings():
    if selected != "Custom":
        settings = Settings.from_name(selected)
        settings.agent.index.paper_directory = PAPERS_PATH
        return settings
    # Custom sliders
    chunk_size = st.sidebar.number_input("Chunk Size (characters)", 500, 5000, 2250, 250)
    custom = {
        "temperature": st.sidebar.slider("Temperature", 0.0, 1.0, 0.0, 0.05),
        "parsing": {
            "chunk_size": chunk_size,
            "overlap": st.sidebar.number_input("Overlap (characters)", 0, min(1000, chunk_size - 1), 200, 50),
        },
        "answer": {
            "evidence_k":                st.sidebar.number_input("Evidence k",1,50,30),
            "answer_max_sources":        st.sidebar.number_input("Max Sources",1,20,5),
            "evidence_detailed_citations": st.sidebar.checkbox("Detailed Citations", True),
            "evidence_summary_length": f"about {st.sidebar.slider('Summary Length (words)', 50, 500, 200, 50)} words"
        },
        "agent": {
            "search_count":            st.sidebar.number_input("Search Count",1,5,1),
            "return_paper_metadata":   st.sidebar.checkbox("Return Metadata", True)
        }
    }
    settings = Settings(**custom)
    settings.agent.index.paper_directory = PAPERS_PATH
    return settings

settings = build_settings()
st.sidebar.caption(
    f"Answer model: {settings.llm} · Evidence model: {settings.summary_llm} "
    f"· Embeddings: {settings.embedding}"
)
st.sidebar.caption(
    f"Evidence passages: {settings.answer.evidence_k} · "
    f"Maximum sources: {settings.answer.answer_max_sources}"
)

# ————————— Metadata Enrichment (cached) —————————
@st.cache_data(ttl=24*3600)
def load_metadata(papers_dir: str):
    meta_path = ROOT / "metadata.json"
    if meta_path.exists():
        with meta_path.open(encoding="utf-8-sig") as source:
            return json.load(source)
    # Enrichment belongs in an explicit pipeline, not in application startup.
    return {path.name: {"title": path.stem} for path in Path(papers_dir).glob("*.pdf")}

metadata_map = load_metadata(PAPERS_PATH)
st.session_state.metadata_map = metadata_map

# ————————— Chat Interface —————————
if "history" not in st.session_state:
    st.session_state.history = []
if "total_cost" not in st.session_state:
    st.session_state.total_cost = 0.0

query = st.text_input("Ask a question about your PDF library:")
if st.button("Send") and query:
    with st.spinner("Retrieving answer…"):
        start = time.time()
        try:
            resp = ask(query, settings=settings)
            sess = resp.session  # PQASession

            # 1) Get the answer (formatted if available, else raw)
            if sess.formatted_answer:
                ans = sess.formatted_answer
            else:
                ans = sess.answer or "No answer returned."

            # 2) Get the evidence snippets (a list of Context objects)
            evs = sess.contexts or []

            # 3) Get cost directly from the session and append to session_state
            cost = sess.cost

            st.session_state.total_cost += cost

        except Exception as e:
            ans, evs, cost = f"Error: {e}", [], 0.0

        elapsed = time.time() - start

    # 4) Append to history
    st.session_state.history.append((query, ans, evs, elapsed, cost))

# — Display chat history —————————
for q, a, ctx_list, el, cst in reversed(st.session_state.history):
    st.markdown(f"**You:** {q}")
    st.markdown(f"**Answer ({el:.2f}s, Cost: ${cst:.4f}):**  {a}")

    # Each `c` is a Context object
    for c in ctx_list:
        snippet_text = c.text.text          # the actual snippet string
        paper_doc    = c.text.doc           # a DocDetails object
        paper_id     = c.text.name          # <-- the filename or paper identifier

        # Look up metadata: title & authors
        meta    = st.session_state.metadata_map.get(paper_id, {})
        title   = meta.get("title", paper_id)
        authors = ", ".join(meta.get("authors", []))

        # Citation string from the DocDetails
        citation_str = paper_doc.citation  # e.g. full APA style

        # Page number (if available)
        page_num = getattr(c, "page", None)

        # Build a clickable link to the local PDF
        link = os.path.join(PAPERS_PATH, paper_id)

        # Format how you want to display the citation
        cite_display = f"{title} — {authors}" if authors else title
        if page_num is not None:
            cite_display += f" (p. {page_num})"

        st.markdown(f"> {snippet_text}\n> [📄 {cite_display}]({link})")

# ————————— Sidebar: Metrics —————————
st.sidebar.markdown("---")
st.sidebar.header("Session Metrics")
st.sidebar.markdown(f"**Total Cost:** ${st.session_state.total_cost:.4f}")

