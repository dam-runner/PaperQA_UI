import asyncio
import importlib.util
import json
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from zotero_local import (
    LocalZotero, catalog_records, collection_selection, duplicate_preview,
    make_registry, publish_collection, read_collection, refresh_preview,
)
from zotero_sources import SourceRegistry, corpus_lock


class LocalIntakeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "managed"
        self.pdf = self.root / "original.pdf"
        self.pdf.write_bytes(b"%PDF-1.4 Synthetic evidence")
        self.collection = {"key": "COLL0001", "data": {"name": "Core Research", "parentCollection": False}}

    def rows(self, title="Evidence paper", pdf_key="ATT00001", item_type="journalArticle"):
        return {
            "ITEM0001": {"key": "ITEM0001", "version": 1, "data": {"itemType": item_type, "title": title, "DOI": "10.123/test", "date": "2025", "creators": [{"lastName": "Author"}]}},
            pdf_key: {"key": pdf_key, "data": {"itemType": "attachment", "contentType": "application/pdf", "parentItem": "ITEM0001"}},
        }

    def registry(self, rows=None):
        rows = rows or self.rows()
        client = SimpleNamespace(attachment_path=lambda key: self.pdf)
        items, sources = catalog_records(rows, client, {})
        return make_registry(items, sources, self.directory,
            {"type": "user", "id": "personal", "server_id": "test-server"},
            {"key": "COLL0001", "name": "Core Research"}, rows)

    def test_preview_is_read_only_and_identical_pdfs_are_processed_once(self):
        rows = self.rows()
        rows.update({
            "ITEM0002": {"key": "ITEM0002", "data": {"itemType": "preprint", "title": "Evidence paper", "DOI": "https://doi.org/10.123/TEST"}},
            "ATT00002": {"key": "ATT00002", "data": {"itemType": "attachment", "contentType": "application/pdf", "parentItem": "ITEM0002"}},
        })
        registry = self.registry(rows)
        self.assertEqual(len(registry["items"]), 2)
        self.assertEqual(len(registry["sources"]), 2)
        self.assertEqual(len(registry["files"]), 1)
        preview = refresh_preview(registry, self.directory)
        self.assertTrue(any(group["cross_item_type"] for group in preview["duplicate_groups"]))
        self.assertTrue(all(group["action"] == "review_only" for group in preview["duplicate_groups"]))
        self.assertFalse(self.directory.exists())
        publish_collection(registry, self.directory, rows)
        prepared = SourceRegistry(self.directory / "sources.json", self.directory / "papers")
        prepared.verify_corpus()
        self.assertEqual(self.pdf.read_bytes(), b"%PDF-1.4 Synthetic evidence")
        self.assertEqual(len(next(iter(prepared.data["files"].values()))["source_ids"]), 2)

    def test_refresh_reuses_copies_and_replaces_metadata_without_touching_originals(self):
        first = self.registry()
        publish_collection(first, self.directory, self.rows())
        old = next((self.directory / "papers").glob("*.pdf"))
        modified = old.stat().st_mtime_ns
        publish_collection(self.registry(), self.directory, self.rows())
        self.assertEqual(old.stat().st_mtime_ns, modified)
        updated = self.registry(self.rows(title="Corrected title"))
        preview = refresh_preview(updated, self.directory)
        self.assertEqual(preview["new_or_changed_files"], 1)
        self.assertEqual(preview["removed_or_replaced_files"], 1)
        publish_collection(updated, self.directory, self.rows(title="Corrected title"))
        self.assertFalse(old.exists())
        self.assertTrue(self.pdf.exists())
        SourceRegistry(self.directory / "sources.json", self.directory / "papers").verify_corpus()

    def test_unavailable_pdf_does_not_remove_its_parent_metadata(self):
        client = SimpleNamespace(attachment_path=lambda key: self.root / "missing.pdf")
        items, sources = catalog_records(self.rows(), client, {})
        self.assertEqual(len(items), 1)
        self.assertEqual(next(iter(sources.values()))["status"], "unavailable")
        registry = make_registry(items, sources, self.directory, {"type": "user", "id": "personal"}, {"name": "Core Research"}, {})
        self.assertEqual(refresh_preview(registry, self.directory)["items_without_available_pdf"], 1)
        with self.assertRaisesRegex(ValueError, "No available PDFs"):
            publish_collection(registry, self.directory, {})

    def test_url_only_attachment_is_distinct_from_a_missing_file_and_never_downloaded(self):
        rows = self.rows()
        rows["ATT00001"]["data"]["linkMode"] = "linked_url"
        client = SimpleNamespace(attachment_path=lambda key: self.fail("URL-only attachments must not be fetched"))
        items, sources = catalog_records(rows, client, {})
        registry = make_registry(items, sources, self.directory, {"type": "user", "id": "personal"}, {"name": "Core Research"}, {})
        preview = refresh_preview(registry, self.directory)
        self.assertEqual(preview["url_only_pdf_links"], 1)
        self.assertEqual(preview["unavailable_pdfs"], 0)
        self.assertEqual(preview["items_without_available_pdf"], 1)

    def test_interrupted_refresh_blocks_queries_until_a_complete_retry(self):
        publish_collection(self.registry(), self.directory, self.rows())
        with patch("zotero_local.copy_verified", side_effect=OSError("Interrupted")):
            with self.assertRaisesRegex(OSError, "Interrupted"):
                publish_collection(self.registry(), self.directory, self.rows())
        registry = SourceRegistry(self.directory / "sources.json", self.directory / "papers")
        with self.assertRaisesRegex(ValueError, "interrupted"):
            registry.verify_corpus()
        publish_collection(self.registry(), self.directory, self.rows())
        registry.verify_corpus()

    def test_refresh_and_query_cannot_overlap(self):
        with corpus_lock(self.directory):
            with self.assertRaisesRegex(ValueError, "busy"):
                publish_collection(self.registry(), self.directory, self.rows())

    def test_duplicate_report_preserves_cross_type_and_missing_pdf_cases(self):
        rows = self.rows()
        rows["ITEM0002"] = {"key": "ITEM0002", "data": {"title": "Evidence paper", "itemType": "webpage", "DOI": "doi:10.123/TEST"}}
        registry = self.registry(rows)
        groups = duplicate_preview(registry["items"], registry["sources"])
        self.assertEqual(groups[0]["basis"], "same_doi")
        self.assertTrue(groups[0]["cross_item_type"])
        self.assertTrue(groups[0]["pdf_on_some_records_only"])
        self.assertEqual(len(groups[0]["items"]), 2)

    def test_collection_selection_and_descendants_do_not_guess_or_duplicate(self):
        duplicate = {"key": "COLL0002", "data": {"name": "Core Research", "parentCollection": "COLL0001"}}
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            collection_selection([self.collection, duplicate], ["Core Research"])
        self.assertEqual(collection_selection([self.collection, duplicate], ["COLL0001"]), [self.collection])
        client = SimpleNamespace(all=lambda endpoint: list(self.rows().values()))
        self.assertEqual(len(read_collection(client, self.collection, [self.collection, duplicate])), 2)

    def test_pagination_rejects_repeated_keys_and_incomplete_pages(self):
        client = LocalZotero()
        row = {"key": "ITEM0001"}
        with patch.object(client, "get", side_effect=[([row], {"Total-Results": "2"}), ([row], {"Total-Results": "2"})]):
            with self.assertRaisesRegex(ValueError, "repeated"):
                client.all("collections")

    @unittest.skipUnless(importlib.util.find_spec("paperqa"), "Install PaperQA for real index reconciliation")
    def test_real_index_reuses_unchanged_files_and_refreshes_edits_and_removals(self):
        with asyncio.Runner() as runner, \
             patch.dict(os.environ, {"PQA_HOME": str(self.root / "pqa"), "LITELLM_LOCAL_MODEL_COST_MAP": "True"}), \
             patch.object(socket.socket, "connect", side_effect=AssertionError("No network")) as network:
            import pymupdf
            from paperqa import Docs, Settings
            from paperqa_compat import install_paperqa_fixes
            install_paperqa_fixes()
            from paperqa.agents.search import get_directory_index

            def pdf(text):
                document = pymupdf.open()
                document.new_page().insert_text((72, 72), "\n".join([text] * 12))
                self.pdf.write_bytes(document.tobytes())
                document.close()

            settings = Settings(parsing={"defer_embedding": True})
            settings.agent.index.paper_directory = self.directory / "papers"
            settings.agent.index.index_directory = self.root / "indexes"
            calls = []
            original_add = Docs.aadd

            async def counted_add(this, *args, **kwargs):
                calls.append(kwargs["path"])
                return await original_add(this, *args, **kwargs)

            async def build(rows):
                publish_collection(self.registry(rows), self.directory, rows)
                registry = SourceRegistry(self.directory / "sources.json", self.directory / "papers")
                registry.configure(settings)
                index = await get_directory_index(settings=settings)
                try:
                    self.assertEqual(set(await index.index_files), set(registry.data["files"]))
                    for filename in registry.data["files"]:
                        stored = await index.get_saved_object(filename)
                        expected = next(iter(registry.data["items"].values()))["title"]
                        if len(registry.data["items"]) == 1:
                            self.assertIn(expected, next(iter(stored.docs.values())).citation)
                finally:
                    index._writer = index._searcher = index._index = None
                return settings.agent.index.name

            with patch.object(Docs, "aadd", new=counted_add):
                pdf("Evidence about speech recognition. ")
                first_name = runner.run(build(self.rows()))
                self.assertEqual(len(calls), 1)
                self.assertEqual(runner.run(build(self.rows())), first_name)
                self.assertEqual(len(calls), 1)
                self.assertEqual(runner.run(build(self.rows(title="Corrected paper"))), first_name)
                self.assertEqual(len(calls), 2)
                pdf("Changed evidence about multilingual speech. ")
                self.assertEqual(runner.run(build(self.rows(title="Corrected paper"))), first_name)
                self.assertEqual(len(calls), 3)
                # Replace a filename by a genuinely different attachment/item; the old
                # file must disappear from retrieval rather than lingering in the index.
                different = self.rows(title="New attachment", pdf_key="ATT00002")
                runner.run(build(different))
                self.assertEqual(len(calls), 4)
            self.assertEqual(network.call_count, 0)
