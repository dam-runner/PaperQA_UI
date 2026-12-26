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
