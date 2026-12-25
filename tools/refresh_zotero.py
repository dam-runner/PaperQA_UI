"""Preview or publish collection PDF corpora from local Zotero; never edit Zotero."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zotero_local import LocalZotero, catalog_records, collection_selection, make_registry, publish_collection, read_collection, refresh_preview, review_markdown
from zotero_sources import atomic_write, corpus_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", action="append", help="Exact collection name or key; repeat to prepare separate scopes")
    parser.add_argument("--list-collections", action="store_true")
    parser.add_argument("--apply", action="store_true", help="Publish derived corpora and catalog. Without this, preview only.")
    parser.add_argument("--report", type=Path, help="Optional private JSON report including duplicate evidence")
    parser.add_argument("--root", type=Path, default=ROOT / "data/zotero", help="Managed derived output directory")
    args = parser.parse_args()
    try:
        client = LocalZotero()
        collections = client.all("collections")
        if args.list_collections:
            for row in collections:
                print(f"{row['key']}  {row['data']['name']}")
            return 0
        selected = collection_selection(collections, args.collection or ["Core Research", "Related Research"])
        prepared, reports, path_cache = [], [], {}
        for collection in selected:
            print(f"Reading {collection['data']['name']} and its subcollections...", flush=True)
            rows = read_collection(client, collection, collections)
            items, sources = catalog_records(rows, client, path_cache)
            directory = args.root.resolve() / collection["key"]
            registry = make_registry(items, sources, directory,
                {"type": "user", "id": "personal", "server_id": client.server_id},
                {"key": collection["key"], "name": collection["data"]["name"]}, rows)
            report = refresh_preview(registry, directory)
            reports.append(report)
            prepared.append((registry, directory, rows))
            counts = {key: value for key, value in report.items() if key not in {"duplicate_groups", "unavailable_attachments"}}
            print(json.dumps(counts, ensure_ascii=False), flush=True)
            print(f"Duplicate evidence groups: {len(report['duplicate_groups'])} (overlapping, review only)", flush=True)
        # Confirm no edits occurred after the first page, before any publication.
        client.get("collections", format="json", limit=1)
        if args.report:
            payload = {"mode": "apply" if args.apply else "preview", "server_id": client.server_id,
                       "library_version": client.library_version, "collections": reports}
            atomic_write(args.report.resolve(), (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            atomic_write(args.report.resolve().with_suffix(".md"), review_markdown(reports).encode("utf-8"))
        if args.apply:
            with corpus_lock(args.root.resolve()):
                catalog_path = args.root.resolve() / "catalog.json"
                catalog = json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else {"schema_version": 1, "profiles": {}}
                for registry, directory, rows in prepared:
                    publish_collection(registry, directory, rows)
                    catalog["profiles"][registry["collection"]["key"]] = {
                        "label": registry["collection"]["name"], "sources_path": str(directory / "sources.json"),
                        "papers_directory": registry["papers_directory"],
                    }
                atomic_write(catalog_path, (json.dumps(catalog, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            print("Published managed collections. Restart chat to choose a Zotero scope. No model calls made.")
        else:
            print("Preview only: no corpora or Zotero records changed. Use --apply to publish derived copies.")
        return 0
    except (ValueError, KeyError, OSError) as error:
        print(f"Refresh failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
