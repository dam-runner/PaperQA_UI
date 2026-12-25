import os
import logging
import time
import mimetypes
import json
from contextlib import nullcontext
from pathlib import Path

from dotenv import load_dotenv

import streamlit as st

from paperqa import Settings, ask
from paperqa_compat import install_paperqa_fixes
from zotero_sources import SourceRegistry, evidence_anchor, link_answer

# ————————— Configuration —————————
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
install_paperqa_fixes()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
papers_path = Path(os.path.expandvars(os.getenv("PAPERS_PATH", "papers/"))).expanduser()
PAPERS_PATH = str((ROOT / papers_path).resolve())

if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY in environment")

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

source_path = ROOT / Path(os.path.expandvars(os.getenv("ZOTERO_SOURCES_PATH", "data/zotero_sources.json"))).expanduser()
catalog_path = ROOT / Path(os.path.expandvars(os.getenv("ZOTERO_CATALOG_PATH", "data/zotero/catalog.json"))).expanduser()
if catalog_path.exists():
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if catalog.get("schema_version") != 1:
            raise ValueError("Unsupported Zotero collection catalog")
        profiles = catalog["profiles"]
        choices = sorted(profiles, key=lambda key: (profiles[key]["label"] != "Core Research", profiles[key]["label"], key))
        scope = st.sidebar.selectbox("Library scope", choices + ["legacy"],
            format_func=lambda key: profiles[key]["label"] if key != "legacy" else "Existing PDF folder")
        if scope != "legacy":
            PAPERS_PATH = str(Path(profiles[scope]["papers_directory"]).resolve())
            source_path = Path(profiles[scope]["sources_path"]).resolve()
    except (ValueError, KeyError, OSError) as error:
        st.error(f"Prepared Zotero collections unavailable: {error}")
        st.stop()
if not os.path.isdir(PAPERS_PATH):
    st.error(f"PAPERS_PATH not found: {PAPERS_PATH}")
    st.stop()
history_scope = str(source_path) + "|" + PAPERS_PATH
if st.session_state.get("history_scope") != history_scope:
    st.session_state.history = []
    st.session_state.history_scope = history_scope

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
index_path = Path(os.path.expandvars(os.getenv("PQA_INDEX_DIRECTORY", "data/paperqa_indexes"))).expanduser()
settings.agent.index.index_directory = (ROOT / index_path).resolve()
source_registry = None
source_error = None
if source_path.exists():
    try:
        source_registry = SourceRegistry(source_path, PAPERS_PATH)
        source_registry.configure(settings)
        if source_registry.data.get("collection"):
            available = {source["item_key"] for source in source_registry.data["sources"].values() if source["sha256"]}
            st.sidebar.caption(f"{len(source_registry.data['items'])} Zotero records · {len(source_registry.data['files'])} unique PDFs · "
                               f"{len(set(source_registry.data['items']) - available)} records without available PDFs")
    except (ValueError, KeyError, OSError) as error:
        source_registry = None
        source_error = str(error)
        st.sidebar.warning(f"Prepared sources unavailable: {error}")
else:
    st.sidebar.info("Prepare Zotero sources to enable verified attachment links. See README.md.")
st.sidebar.caption(
    f"Answer model: {settings.llm} · Evidence model: {settings.summary_llm} "
    f"· Embeddings: {settings.embedding}"
)
st.sidebar.caption(
    f"Evidence passages: {settings.answer.evidence_k} · "
    f"Maximum sources: {settings.answer.answer_max_sources}"
)
st.sidebar.caption(f"PDF folder: {PAPERS_PATH}")
st.sidebar.caption(f"Index folder: {settings.agent.index.index_directory}")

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
            if source_error:
                raise ValueError(f"Repair prepared sources before querying: {source_error}")
            with source_registry.query_guard() if source_registry is not None else nullcontext():
                if source_registry is not None:
                    source_registry.verify_corpus()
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
for history_index, (q, a, ctx_list, el, cst) in reversed(list(enumerate(st.session_state.history))):
    st.markdown(f"**You:** {q}")
    st.markdown(f"**Answer ({el:.2f}s, Cost: ${cst:.4f}):**  {link_answer(a, ctx_list, history_index)}")

    for context_index, context in enumerate(ctx_list):
        anchor = evidence_anchor(history_index, context_index)
        st.markdown(f'<a id="{anchor}"></a>', unsafe_allow_html=True)
        st.caption(f"Source {context_index + 1}")
        resolved = source_registry.resolve(context) if source_registry is not None else None
        st.text(resolved["title"] if resolved else context.text.doc.citation)
        if resolved and resolved["pages"]:
            first, last = resolved["pages"]
            st.caption(f"PDF page {first}" if first == last else f"PDF pages {first}–{last}")
        else:
            st.caption("PDF page unavailable")
        with st.expander("Evidence and source links"):
            if context.text.text:
                st.caption("Retrieved source text")
                st.text(context.text.text)
            else:
                st.caption("Raw passage text was not retained by PaperQA.")
            if getattr(context, "context", None):
                st.caption("Generated evidence summary")
                st.text(context.context)
            if resolved:
                st.caption(resolved["message"])
                for match_index, match in enumerate(resolved.get("matching_items", [])):
                    st.link_button(f"Matching Zotero record {match_index + 1}: {match['title']}", match["item_url"])
                if resolved["pdf_url"]:
                    st.link_button("Open PDF in Zotero", resolved["pdf_url"])
                    st.code(resolved["pdf_url"], language=None)
                if resolved["item_url"]:
                    st.link_button("Select Zotero item", resolved["item_url"])
                if resolved["download"] is not None:
                    st.download_button(
                        "Download verified local copy", resolved["download"], resolved["filename"],
                        mime=mimetypes.guess_type(resolved["filename"])[0] or "application/octet-stream",
                        key=f"download-{anchor}",
                    )
            else:
                st.caption("No prepared source identity; no file link was guessed.")

# ————————— Sidebar: Metrics —————————
st.sidebar.markdown("---")
st.sidebar.header("Session Metrics")
st.sidebar.markdown(f"**Total Cost:** ${st.session_state.total_cost:.4f}")

