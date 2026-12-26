"""Exercise the pinned dependency's real manifest loader and cache save path."""

import asyncio
import importlib.util
import os
from pathlib import Path
import pickle
import socket
import tempfile
import unittest
from unittest.mock import patch
import zlib


@unittest.skipUnless(importlib.util.find_spec("paperqa"), "Install PaperQA for compatibility checks")
class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Windows event loops create an internal socket pair, before network blocking.
        self.runner = asyncio.Runner()
        self.runner.__enter__()
        self.addCleanup(self.runner.close)
        environment = patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "PQA_HOME": str(self.root / "pqa")})
        environment.start()
        self.addCleanup(environment.stop)
        network = patch.object(socket.socket, "connect", side_effect=AssertionError("No network"))
        connect = network.start()
        self.addCleanup(network.stop)
        self.addCleanup(lambda: self.assertEqual(connect.call_count, 0))
        from paperqa_ui.compatibility import install_paperqa_fixes
        install_paperqa_fixes()
        from paperqa.agents import search
        self.search = search

    def test_manifest_reads_unicode_with_explicit_encoding(self):
        import anyio
        manifest = self.root / "manifest.csv"
        title = 'Children’s speech: “recognition” — 日本語'
        manifest.write_text(f'file_location,title\npaper.pdf,{title}\n', encoding="utf-8-sig")
        original_open = anyio.open_file

        async def require_encoding(*args, **kwargs):
            self.assertEqual(kwargs.get("encoding"), "utf-8-sig")
            return await original_open(*args, **kwargs)

        with patch.object(anyio, "open_file", side_effect=require_encoding):
            rows = self.runner.run(self.search.maybe_get_manifest(anyio.Path(manifest)))
        self.assertEqual(rows["paper.pdf"]["title"], title)

    def test_invalid_or_missing_manifest_does_not_fall_back_to_guessed_metadata(self):
        import anyio
        manifest = anyio.Path(self.root / "manifest.csv")
        with self.assertRaises(FileNotFoundError):
            self.runner.run(self.search.maybe_get_manifest(manifest))
        Path(str(manifest)).write_text("file_location,title\npaper.pdf,A\npaper.pdf,B\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.runner.run(self.search.maybe_get_manifest(manifest))

    def test_empty_cache_can_be_saved_twice_and_reopened(self):
        async def exercise():
            index = self.search.SearchIndex(index_directory=self.root, index_name="test")
            try:
                await index.save_index()
                first = Path(str(await index.file_index_filename)).read_bytes()
                # This second save deterministically truncated files.zip upstream.
                await index.save_index()
                self.assertEqual(Path(str(await index.file_index_filename)).read_bytes(), first)
                self.assertEqual(pickle.loads(zlib.decompress(first)), {})
                index._index_files = {}
                self.assertEqual(await index.index_files, {})
            finally:
                index._writer = index._searcher = index._index = None
        self.runner.run(exercise())

    def test_equal_text_sources_keep_separate_cached_identities_and_repair_preserves_shared_object(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from paperqa import Docs, Settings
        from paperqa.types import Doc, Text
        from paperqa_ui.indexing import index_object, repair_cache
        settings = Settings()
        settings.agent.index.index_directory = self.root
        settings.agent.index.name = "identity-test"
        files = {'a.pdf': {'sha256': 'a' * 64, 'docname': 'SourceA'},
                 'b.pdf': {'sha256': 'b' * 64, 'docname': 'SourceB'}}
        registry = SimpleNamespace(data={'files': files}, query_guard=nullcontext, verify_corpus=lambda: None)

        async def exercise():
            index = index_object(settings)
            try:
                for name, file in files.items():
                    doc = Doc(docname=file['docname'], citation=file['docname'], dockey=file['sha256'])
                    cached = Docs(docs={doc.dockey: doc}, texts=[Text(text='Identical extracted text',
                        name=doc.docname + ' pages 1-1', doc=doc, embedding=[0.1, 0.2])])
                    await index.add_document({'file_location': name, 'body': 'Identical extracted text',
                                              'title': 'Research', 'year': '2026'}, document=cached)
                await index.save_index()
                entries = await index.index_files
                self.assertNotEqual(entries['a.pdf'], entries['b.pdf'])
                for name, file in files.items():
                    self.assertTrue(await index.filecheck(name, 'Identical extracted text'))
                    self.assertFalse(await index.filecheck(name, 'Changed text'))
                    cached = await index.get_saved_object(name)
                    self.assertEqual(next(iter(cached.docs.values())).docname, file['docname'])
                # Reproduce an old text-only map collision without corrupting bytes.
                entries['b.pdf'] = entries['a.pdf']
                await index.save_index()
            finally:
                index._writer = index._searcher = index._index = None
        self.runner.run(exercise())
        with patch('paperqa_ui.indexing.asyncio.run', side_effect=self.runner.run):
            receipt = repair_cache(settings, registry)
        self.assertEqual(receipt['verified'], 1)
        self.assertEqual(set(receipt['requeued']), {'b.pdf'})

        async def verify():
            index = index_object(settings)
            try:
                self.assertEqual(set(await index.index_files), {'a.pdf'})
                self.assertEqual(await index.count, 1)
                cached = await index.get_saved_object('a.pdf')
                self.assertEqual(next(iter(cached.docs.values())).docname, 'SourceA')
            finally:
                index._writer = index._searcher = index._index = None
        self.runner.run(verify())

    def test_failed_atomic_replacement_preserves_previous_cache(self):
        async def exercise():
            index = self.search.SearchIndex(index_directory=self.root, index_name="test")
            try:
                await index.save_index()
                target = Path(str(await index.file_index_filename))
                previous = target.read_bytes()
                index._index_files = {"paper.pdf": "new-hash"}
                index.changed = True
                with patch("paperqa_ui.sources.os.replace", side_effect=OSError("Simulated interrupted replacement")):
                    with self.assertRaisesRegex(OSError, "interrupted"):
                        await index.save_index()
                self.assertEqual(target.read_bytes(), previous)
                self.assertTrue(index.changed)
                await index.save_index()
                self.assertEqual(pickle.loads(zlib.decompress(target.read_bytes())), {"paper.pdf": "new-hash"})
            finally:
                index._writer = index._searcher = index._index = None
        self.runner.run(exercise())

    def test_windows_temporary_replacement_denial_recovers(self):
        from paperqa_ui.sources import atomic_write
        target = self.root / "files.zip"
        target.write_bytes(b"previous checkpoint")
        original = os.replace
        attempts = []

        def temporarily_busy(source, destination):
            attempts.append(True)
            if len(attempts) < 3:
                self.assertEqual(target.read_bytes(), b"previous checkpoint")
                raise PermissionError("Simulated Windows sharing violation")
            return original(source, destination)

        with patch("paperqa_ui.sources.os.replace", side_effect=temporarily_busy), \
             patch("paperqa_ui.sources.time.sleep"):
            atomic_write(target, b"complete replacement")
        self.assertEqual(target.read_bytes(), b"complete replacement")
        self.assertEqual(len(attempts), 3)
        self.assertFalse(list(self.root.glob(".sources-*")))

    def test_pacing_keeps_existing_index_identity_and_requeues_only_failures(self):
        from paperqa import Settings
        from paperqa_ui.config import configure_index
        from paperqa_ui.indexing import clear_failed
        settings = Settings.from_name("fast")
        settings.agent.index.paper_directory = str(self.root)
        previous = settings.get_index_name()
        configure_index(settings, self.root)
        self.assertEqual(settings.get_index_name(), previous)
        model = settings.get_embedding_model()
        self.assertEqual(model.config['rate_limit'], '400000/minute')
        self.assertEqual(settings.agent.index.concurrency, 1)
        self.assertEqual(settings.agent.index.batch_size, 1)
        settings.agent.index.index_directory = self.root
        settings.agent.index.name = "recovery-test"

        async def exercise():
            from paperqa_ui.indexing import index_object
            index = index_object(settings)
            try:
                # Save a real retrieval entry and an upstream-style failed marker.
                await index.add_document({'file_location': 'success.pdf', 'body': 'Saved research',
                                          'title': 'Research', 'year': '2026'})
                await index.mark_failed_document('failed.pdf')
                await index.save_index()
                previous = Path(str(await index.file_index_filename)).read_bytes()
            finally:
                index._writer = index._searcher = index._index = None
            self.assertEqual(await clear_failed(settings), 1)
            reopened = index_object(settings)
            try:
                self.assertEqual(set(await reopened.index_files), {'success.pdf'})
                self.assertEqual(await reopened.count, 1)
                backups = list((self.root / 'recovery-test').glob('files.before-reset-*.zip'))
                self.assertEqual(len(backups), 1)
                self.assertEqual(backups[0].read_bytes(), previous)
                self.assertEqual(await clear_failed(settings), 0)
            finally:
                reopened._writer = reopened._searcher = reopened._index = None
        self.runner.run(exercise())
