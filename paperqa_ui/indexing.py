"""Index planning, migration reuse and explicit batch processing; no answering."""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path

from paperqa_ui.sources import SourceRegistry, atomic_write, manifest_record, sha256_file


def index_object(settings):
    from paperqa.agents.search import SearchIndex
    return SearchIndex(fields=["file_location", "body", "title", "year"],
        index_name=settings.agent.index.name or settings.get_index_name(),
        index_directory=settings.agent.index.index_directory)


def index_plan(settings, registry):
    """Read an existing trusted local PaperQA map; never create an index or call APIs."""
    import pickle
    import zlib
    path = Path(settings.agent.index.index_directory) / settings.agent.index.name / "files.zip"
    files = pickle.loads(zlib.decompress(path.read_bytes())) if path.exists() else {}
    expected = set(registry.data["files"])
    failed = sorted(key for key in expected if files.get(key) == "ERROR")
    pending = sorted(expected - set(files))
    removed = sorted(set(files) - expected)
    return {"index_name": settings.agent.index.name, "total": len(expected),
            "indexed": len(expected & set(files)) - len(failed),
            "pending": pending, "failed": failed, "removed": removed}


def require_ready(settings, registry):
    plan = index_plan(settings, registry)
    if plan["pending"] or plan["failed"] or plan["removed"]:
        raise ValueError(f"Index needs attention: {len(plan['pending'])} pending, {len(plan['failed'])} failed, "
                         f"{len(plan['removed'])} stale. Run tools/index_papers.py --build with the same preset, or enable automatic indexing.")
    return plan


async def clear_failed(settings):
    """Requeue failed entries, preserving every successfully indexed PDF."""
    index = index_object(settings)
    try:
        failures = [name for name, state in (await index.index_files).items() if state == "ERROR"]
        if failures:
            target = Path(str(await index.file_index_filename))
            backup = target.with_name("files.before-reset-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".zip")
            atomic_write(backup, target.read_bytes())
            for filename in failures:
                await index.remove_from_index(filename)
            await index.save_index()
        return len(failures)
    finally:
        index._writer = index._searcher = index._index = None


def reset_failed(settings, registry):
    """Local-only repair: back up the map and put failed PDFs back in the queue."""
    with registry.query_guard():
        registry.verify_corpus()
        return asyncio.run(clear_failed(settings))


def repair_cache(settings, registry):
    """Verify local cached identities; requeue failed/invalid entries without APIs."""
    async def repair():
        index = index_object(settings)
        problems = {}
        verified = 0
        try:
            for name, state in list((await index.index_files).items()):
                if name not in registry.data['files']:
                    continue  # Normal directory reconciliation handles stale files.
                try:
                    if state == 'ERROR':
                        raise ValueError('Previous processing failed')
                    cached = await index.get_saved_object(name)
                    expected = registry.data['files'][name]
                    if cached is None or len(cached.docs) != 1 or not cached.texts:
                        raise ValueError('Missing or empty cached document')
                    doc = next(iter(cached.docs.values()))
                    if str(doc.dockey) != expected['sha256'] or doc.docname != expected['docname']:
                        raise ValueError('Cached citation identity differs from prepared PDF')
                    if any(str(text.doc.dockey) != str(doc.dockey) or text.doc.docname != doc.docname for text in cached.texts):
                        raise ValueError('Passage identity differs from cached document')
                    if not settings.parsing.defer_embedding and any(text.embedding is None for text in cached.texts):
                        raise ValueError('Cached passage has no embedding')
                    verified += 1
                except Exception as error:
                    problems[name] = str(error)
            if problems:
                target = Path(str(await index.file_index_filename))
                backup = target.with_name('files.before-repair-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.zip')
                atomic_write(backup, target.read_bytes())
                for name in problems:
                    await index.delete_document(name)
                    (await index.index_files).pop(name)
                    index.changed = True
                # Preserve all cached objects: old text-only keys may be shared by
                # another valid entry. Never delete that entry's saved embeddings.
                await index.save_index()
            receipt = {'recorded_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                       'verified': verified, 'requeued': problems, 'model_calls': 0}
            directory = Path(settings.agent.index.index_directory) / settings.agent.index.name
            atomic_write(directory / 'repair-report.json', (json.dumps(receipt, indent=2) + '\n').encode('utf-8'))
            return receipt
        finally:
            index._writer = index._searcher = index._index = None
    with registry.query_guard():
        registry.verify_corpus()
        return asyncio.run(repair())


async def seed_existing(settings, registry, profiles):
    """Reuse verified, metadata-identical documents from existing scope indexes."""
    if not profiles or settings.agent.index.use_absolute_paper_directory:
        return 0
    target = index_object(settings)
    reused = 0
    try:
        for profile in profiles.values():
            source_registry = SourceRegistry(profile["sources_path"], profile["papers_directory"])
            if source_registry.root == registry.root or source_registry.data["library"] != registry.data["library"]:
                continue
            previous = settings.model_copy(deep=True)
            previous.agent.index.paper_directory = str(source_registry.root)
            source_registry.configure(previous)
            path = Path(previous.agent.index.index_directory) / previous.agent.index.name / "files.zip"
            if not path.exists():
                continue
            source = index_object(previous)
            try:
                with source_registry.query_guard():
                    available = await source.index_files
                    for filename, file in registry.data["files"].items():
                        if filename in await target.index_files or filename not in available or available[filename] == "ERROR":
                            continue
                        if source_registry.data["files"].get(filename) != file:
                            continue
                        if sha256_file(source_registry.corpus_path(filename)) != file["sha256"]:
                            continue
                        cached = await source.get_saved_object(filename)
                        if cached is None or not cached.texts or len(cached.docs) != 1:
                            continue
                        doc = next(iter(cached.docs.values()))
                        record = manifest_record(filename, file, registry.data["items"], registry.data["sources"])
                        if str(doc.dockey) != file["sha256"] or doc.docname != file["docname"] or doc.citation != record["citation"]:
                            continue
                        if not settings.parsing.defer_embedding and any(text.embedding is None for text in cached.texts):
                            continue
                        await target.add_document({"file_location": filename, "body": "".join(text.text for text in cached.texts),
                                                   "title": getattr(doc, "title", None) or filename,
                                                   "year": str(getattr(doc, "year", None) or "Unknown year")}, document=cached)
                        reused += 1
            finally:
                source._writer = source._searcher = source._index = None
        if target.changed:
            await target.save_index()
    finally:
        target._writer = target._searcher = target._index = None
    return reused


def build_batch(settings, registry, *, previous_profiles=None, retry_failed=False):
    from paperqa.agents.search import get_directory_index
    from paperqa_ui.compatibility import install_paperqa_fixes
    install_paperqa_fixes()

    async def build():
        reused = await seed_existing(settings, registry, previous_profiles)
        if retry_failed:
            await clear_failed(settings)
        index = await get_directory_index(settings=settings)
        index._writer = index._searcher = index._index = None
        return reused

    with registry.query_guard():
        registry.verify_corpus()
        before = index_plan(settings, registry)
        reused = asyncio.run(build())
        after = index_plan(settings, registry)
        receipt = {"recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "registry_sha256": registry.fingerprint, "embedding": settings.embedding,
                   "chunk_size": settings.parsing.chunk_size, "overlap": settings.parsing.overlap,
                   "reused_from_previous_indexes": reused, "before": before, "after": after}
        path = Path(settings.agent.index.index_directory) / settings.agent.index.name / "batch-report.json"
        atomic_write(path, (json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    return receipt
