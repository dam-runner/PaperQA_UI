"""Preview pending PDFs, or explicitly build the selected corpus without asking a question."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from paperqa_ui.runtime import configure_runtime_logging
    configure_runtime_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", help="Catalog key/label; defaults to the current shared scope; legacy uses the .env folder")
    parser.add_argument("--preset", default="high_quality", choices=["high_quality", "fast", "wikicrow", "contracrow", "debug"])
    parser.add_argument("--build", action="store_true", help="Process pending PDFs. May incur API charges; no answer is generated.")
    parser.add_argument("--reuse-only", action="store_true", help="Copy compatible cached documents into the shared index without model calls")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously failed PDFs when building")
    args = parser.parse_args()
    try:
        from paperqa import Settings
        from paperqa_ui.compatibility import install_paperqa_fixes
        from paperqa_ui.config import configure_index, load_catalog, resolve_profile
        from paperqa_ui.indexing import build_batch, index_plan, seed_existing
        from paperqa_ui.sources import SourceRegistry
        install_paperqa_fixes()
        catalog = load_catalog()
        profile = resolve_profile(catalog, args.scope)
        registry = SourceRegistry(profile["sources_path"], profile["papers_directory"])
        settings = configure_index(Settings.from_name(args.preset), registry.root)
        registry.configure(settings)
        print(f"Scope: {profile['label']}; preset: {args.preset}; embedding: {settings.embedding}")
        if args.reuse_only:
            if args.build:
                raise ValueError("Choose --reuse-only or --build")
            import asyncio
            with registry.query_guard():
                registry.verify_corpus()
                reused = asyncio.run(seed_existing(settings, registry, catalog.get("archived_profiles")))
            print(f"Reused {reused} cached documents; no model calls made.")
            print(json.dumps({key: len(value) if isinstance(value, list) else value for key, value in index_plan(settings, registry).items()}, indent=2))
            return 0
        if args.build:
            if not os.getenv("OPENAI_API_KEY"):
                raise ValueError("Set OPENAI_API_KEY before building")
            print("Building pending PDFs; model/embedding requests may incur charges.", flush=True)
            receipt = build_batch(settings, registry, previous_profiles=catalog.get("archived_profiles"), retry_failed=args.retry_failed)
            print(json.dumps({"reused_from_previous_indexes": receipt["reused_from_previous_indexes"],
                "after": {key: len(value) if isinstance(value, list) else value for key, value in receipt["after"].items()}}, indent=2))
            print(f"Detailed receipt: {settings.agent.index.index_directory}/{settings.agent.index.name}/batch-report.json")
            return bool(receipt["after"]["pending"] or receipt["after"]["failed"] or receipt["after"]["removed"])
        with registry.query_guard():
            registry.verify_corpus()
            print(json.dumps({key: len(value) if isinstance(value, list) else value for key, value in index_plan(settings, registry).items()}, indent=2))
        print("Preview only. Use --build to index; match the preset used in chat.")
        return 0
    except Exception as error:
        print(f"Indexing failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
