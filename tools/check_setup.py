"""Check local chat configuration without revealing credentials or making API calls."""

import os
from pathlib import Path
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values, load_dotenv
from paperqa_ui.sources import SourceRegistry


def configured_path(name, default):
    return (ROOT / Path(os.path.expandvars(os.getenv(name, default))).expanduser()).resolve()


def main():
    process_key = os.getenv("OPENAI_API_KEY")
    file_key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    load_dotenv(ROOT / ".env")
    problems = []
    print(f"OPENAI_API_KEY: {'configured' if os.getenv('OPENAI_API_KEY') else 'MISSING'} (value hidden; not authenticated)")
    if not os.getenv("OPENAI_API_KEY"):
        problems.append("Set OPENAI_API_KEY in .env.")
    if process_key and file_key and process_key != file_key:
        problems.append("The process OPENAI_API_KEY overrides a different .env key. Restart from a shell with the intended key.")
    papers = configured_path("PAPERS_PATH", "papers/")
    sources = configured_path("ZOTERO_SOURCES_PATH", "data/zotero_sources.json")
    indexes = configured_path("PQA_INDEX_DIRECTORY", "data/paperqa_indexes")
    print(f"PAPERS_PATH: {papers}")
    if papers.is_dir():
        print(f"PDF files: {sum(path.is_file() for path in papers.rglob('*.pdf'))}")
    else:
        problems.append("PAPERS_PATH is not an existing directory.")
    print(f"ZOTERO_SOURCES_PATH: {sources}")
    try:
        registry = SourceRegistry(sources, papers)
        registry.verify_corpus()
        print("Prepared registry, UTF-8 manifest and corpus hashes: OK")
    except (OSError, ValueError, KeyError) as error:
        problems.append(f"Prepared sources: {error}. See the prepare_zotero.py command in README.md.")
    catalog_path = configured_path("ZOTERO_CATALOG_PATH", "data/zotero/catalog.json")
    if catalog_path.exists():
        try:
            import json
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            for profile in catalog["profiles"].values():
                registry = SourceRegistry(profile["sources_path"], profile["papers_directory"])
                with registry.query_guard():
                    registry.verify_corpus()
                print(f"Collection {profile['label']}: {len(registry.data['items'])} records, {len(registry.data['files'])} unique PDFs; hashes OK")
        except (OSError, ValueError, KeyError) as error:
            problems.append(f"Prepared collection: {error}. Repeat tools/refresh_zotero.py --apply.")
    print(f"PQA_INDEX_DIRECTORY: {indexes}")
    caches = list(indexes.glob("*/files.zip"))
    for cache in caches:
        try:
            zlib.decompress(cache.read_bytes())  # Never unpickle diagnostic input.
        except (OSError, zlib.error) as error:
            problems.append(f"Unreadable cache {cache}: {error}. Stop chat and rename its containing index folder before retrying.")
    print(f"Cache files checked: {len(caches)}; a new cache is built on the first question.")
    for problem in problems:
        print(f"CHECK: {problem}")
    print("No API requests made. API access and answer quality remain unverified.")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
