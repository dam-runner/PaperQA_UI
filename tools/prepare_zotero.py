"""Prepare private source identities from the existing Zotero CSV; no network."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
from paperqa_ui.sources import prepare_sources


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "legacy/data/zotero.csv")
    parser.add_argument("--papers", type=Path, default=Path(os.path.expandvars(os.getenv("PAPERS_PATH", "papers/"))).expanduser())
    parser.add_argument("--output", type=Path, default=ROOT / Path(os.getenv("ZOTERO_SOURCES_PATH", "data/zotero_sources.json")).expanduser())
    parser.add_argument("--library-type", choices=["user", "group"], required=True)
    parser.add_argument("--library-id", required=True, help="Use personal as a local namespace, or a numeric group ID")
    args = parser.parse_args()
    try:
        result = prepare_sources(args.csv, ROOT / args.papers, args.output, library_type=args.library_type, library_id=args.library_id)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    files = list(result["files"].values())
    print(f"Items: {len(result['items'])}; PDF attachment records: {len(result['sources'])}; corpus files: {len(files)}")
    print(f"Unique Zotero matches: {sum(len(file['source_ids']) == 1 for file in files)}; "
          f"ambiguous: {sum(len(file['source_ids']) > 1 for file in files)}; "
          f"unmatched: {sum(not file['source_ids'] for file in files)}")


if __name__ == "__main__":
    main()
