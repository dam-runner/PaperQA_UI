"""Shared, repository-relative configuration for chat and batch commands."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRESET = "fast"


def configured_path(name, default):
    return (ROOT / Path(os.path.expandvars(os.getenv(name, default))).expanduser()).resolve()


def load_catalog():
    path = configured_path("ZOTERO_CATALOG_PATH", "data/zotero/catalog.json")
    if not path.exists():
        return {"schema_version": 1, "profiles": {}}
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog.get("schema_version") != 1:
        raise ValueError("Unsupported Zotero collection catalog")
    return catalog


def configure_index(settings, papers_directory):
    settings.agent.index.paper_directory = str(Path(papers_directory).resolve())
    settings.agent.index.index_directory = configured_path("PQA_INDEX_DIRECTORY", "data/paperqa_indexes")
    # Checkpoint each PDF and avoid simultaneous Windows cache replacements.
    # Pacing changes throughput only; it must not select a new embedding index.
    settings.agent.index.concurrency = 1
    settings.agent.index.batch_size = 1
    embedding = dict(settings.embedding_config or {})
    # This pinned LMI factory places embedding_config directly in model.config.
    embedding.setdefault("rate_limit", "400000/minute")
    settings.embedding_config = embedding
    return settings


def resolve_profile(catalog, choice=None):
    profiles = catalog["profiles"]
    if choice == "legacy" or not profiles:
        return {"label": "Existing PDF folder", "papers_directory": str(configured_path("PAPERS_PATH", "papers/")),
                "sources_path": str(configured_path("ZOTERO_SOURCES_PATH", "data/zotero_sources.json"))}
    if choice is None:
        choice = catalog.get("default_profile") or next(iter(profiles))
    matches = [profile for key, profile in profiles.items() if choice == key or profile["label"].casefold() == choice.casefold()]
    if len(matches) != 1:
        raise ValueError("Scope is missing or ambiguous; use a catalog profile key")
    return matches[0]
