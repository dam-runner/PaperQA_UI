import os
import asyncio
import logging
import time
import mimetypes
import json
from contextlib import nullcontext
from pathlib import Path

from dotenv import load_dotenv

import streamlit as st

from paperqa import Settings
import paperqa
from paperqa_ui.compatibility import install_paperqa_fixes
from paperqa_ui.config import DEFAULT_PRESET, configure_index, load_catalog
from paperqa_ui.indexing import build_batch, index_plan, require_ready, seed_existing
from paperqa_ui.sources import SourceRegistry, evidence_anchor, link_answer

# ————————— Configuration —————————

def main():
    ROOT = Path(__file__).resolve().parents[1]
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
    PRESETS = [DEFAULT_PRESET, "high_quality", "wikicrow", "contracrow", "debug", "Custom"]
    selected = st.sidebar.selectbox("Preset Profile", PRESETS)

    source_path = ROOT / Path(os.path.expandvars(os.getenv("ZOTERO_SOURCES_PATH", "data/zotero_sources.json"))).expanduser()
    catalog_path = ROOT / Path(os.path.expandvars(os.getenv("ZOTERO_CATALOG_PATH", "data/zotero/catalog.json"))).expanduser()
    if catalog_path.exists():
        try:
            catalog = load_catalog()
            profiles = catalog["profiles"]
            choices = sorted(profiles, key=lambda key: (key != catalog.get("default_profile"), profiles[key]["label"] != "Core Research", profiles[key]["label"], key))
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
    configure_index(settings, PAPERS_PATH)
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
    st.sidebar.caption("Warnings and failures: data/logs/runtime.log")
    automatic_indexing = st.sidebar.checkbox("Index new PDFs when asking", False)
    if source_registry is not None:
        try:
            plan = index_plan(settings, source_registry)
            st.sidebar.caption(f"This preset: {plan['indexed']}/{plan['total']} indexed; "
                               f"{len(plan['pending'])} pending; {len(plan['failed'])} failed")
            if plan['failed']:
                st.sidebar.warning("Retry failed PDFs with tools/index_papers.py --preset "
                                   f"{selected} --retry-failed --build")
        except (ValueError, OSError) as error:
            st.sidebar.warning(f"Index check failed: {error}")
    if source_registry is not None and st.sidebar.button("Index pending PDFs"):
        try:
            with st.spinner("Indexing pending PDFs; API charges may apply…"):
                receipt = build_batch(settings, source_registry, previous_profiles=load_catalog().get("archived_profiles"))
            st.sidebar.info(f"Indexed: {receipt['after']['indexed']}; failed: {len(receipt['after']['failed'])}")
        except Exception as error:
            logger.exception("Batch indexing failed")
            st.sidebar.error(f"Indexing failed: {error}")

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
                        if automatic_indexing:
                            previous_profiles = load_catalog().get("archived_profiles")
                            if previous_profiles:
                                asyncio.run(seed_existing(settings, source_registry, previous_profiles))
                        else:
                            require_ready(settings, source_registry)
                            settings.agent.rebuild_index = False
                    resp = paperqa.ask(query, settings=settings)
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
                logger.exception("Question failed")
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

