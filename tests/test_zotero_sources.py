import asyncio
import csv
import importlib.util
import json
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from paperqa_ui.sources import SourceRegistry, link_answer, prepare_sources


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.papers = self.root / "papers"
        self.papers.mkdir()
        self.csv = self.root / "zotero.csv"
        self.output = self.root / "sources.json"

    def attachment(self, key="ATT00001", content=b"%PDF-1.4 test content", filename="paper.pdf"):
        path = self.root / "storage" / key / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def export(self, rows):
        with self.csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["Key", "Title", "Author", "Publication Year", "DOI", "File Attachments"])
            writer.writeheader()
            writer.writerows(rows)

    def prepare(self, **kwargs):
        return prepare_sources(self.csv, self.papers, self.output, library_type=kwargs.get("library_type", "user"), library_id=kwargs.get("library_id", "personal"))

    def context(self, registry, filename="paper.pdf", pages="2-4"):
        file = registry["files"][filename]
        doc = SimpleNamespace(docname=file["docname"], dockey=file["sha256"], citation="Original citation")
        return SimpleNamespace(text=SimpleNamespace(name=f"{doc.docname} pages {pages}", doc=doc, text="Retrieved passage"))

    def one_source(self, **kwargs):
        source = self.attachment()
        (self.papers / "paper.pdf").write_bytes(source.read_bytes())
        self.export([{"Key": "ITEM0001", "Title": "Trusted title", "File Attachments": str(source)}])
        data = self.prepare(**kwargs)
        return source, data, SourceRegistry(self.output, self.papers)

    def test_attachment_key_and_physical_page_links_are_distinct_from_item_key(self):
        _, data, registry = self.one_source()
        citation = registry.resolve(self.context(data))
        self.assertEqual(citation["pdf_url"], "zotero://open-pdf/library/items/ATT00001?page=2")
        self.assertEqual(citation["item_url"], "zotero://select/library/items/ITEM0001")
        self.assertEqual(citation["pages"], (2, 4))
        self.assertEqual(citation["title"], "Trusted title")
        self.assertEqual(citation["download"], (self.papers / "paper.pdf").read_bytes())

    def test_group_scope_and_repeated_preparation_are_stable(self):
        _, data, registry = self.one_source(library_type="group", library_id="1234")
        before = self.output.read_bytes()
        manifest_before = registry.manifest_path.read_bytes()
        self.prepare(library_type="group", library_id="1234")
        self.assertEqual(self.output.read_bytes(), before)
        self.assertEqual(registry.manifest_path.read_bytes(), manifest_before)
        self.assertIn("/groups/1234/", registry.resolve(self.context(data))["pdf_url"])

    def test_identical_titles_preserve_distinct_items(self):
        one = self.attachment(content=b"%PDF-1.4 One")
        two = self.attachment("ATT00002", b"%PDF-1.4 Two")
        for path, target in [(one, "one.pdf"), (two, "two.pdf")]:
            (self.papers / target).write_bytes(path.read_bytes())
        self.export([{"Key": key, "Title": "Same title", "File Attachments": str(path)}
                     for key, path in [("ITEM0001", one), ("ITEM0002", two)]])
        data = self.prepare()
        self.assertEqual(len(data["items"]), 2)
        self.assertEqual(len(data["sources"]), 2)
        self.assertNotEqual(data["files"]["one.pdf"]["docname"], data["files"]["two.pdf"]["docname"])

    def test_filename_alone_never_establishes_a_match(self):
        path = self.attachment()
        (self.papers / "paper.pdf").write_bytes(b"%PDF-1.4 A different paper")
        self.export([{"Key": "ITEM0001", "Title": "Title", "File Attachments": str(path)}])
        data = self.prepare()
        result = SourceRegistry(self.output, self.papers).resolve(self.context(data))
        self.assertIsNone(result["item_url"])
        self.assertIsNone(result["pdf_url"])
        self.assertIsNotNone(result["download"])

    def test_identical_pdf_in_multiple_items_remains_ambiguous(self):
        one = self.attachment()
        two = self.attachment("ATT00002")
        (self.papers / "paper.pdf").write_bytes(one.read_bytes())
        self.export([{"Key": key, "Title": "Title", "File Attachments": str(path)}
                     for key, path in [("ITEM0001", one), ("ITEM0002", two)]])
        data = self.prepare()
        self.assertEqual(len(data["files"]["paper.pdf"]["source_ids"]), 2)
        result = SourceRegistry(self.output, self.papers).resolve(self.context(data))
        self.assertIn("Multiple", result["message"])
        self.assertIsNone(result["pdf_url"])
        self.assertIsNone(result["item_url"])

    def test_changed_corpus_blocks_queries_and_stale_links(self):
        _, data, registry = self.one_source()
        (self.papers / "paper.pdf").write_bytes(b"Replacement PDF")
        with self.assertRaisesRegex(ValueError, "Corpus content changed"):
            registry.verify_corpus()
        self.assertIsNone(registry.resolve(self.context(data))["download"])

    def test_changed_zotero_original_keeps_only_item_and_verified_copy(self):
        source, data, registry = self.one_source()
        source.write_bytes(b"A revised attachment")
        result = registry.resolve(self.context(data))
        self.assertIsNone(result["pdf_url"])
        self.assertIsNotNone(result["item_url"])
        self.assertIsNotNone(result["download"])

    def test_linked_files_have_no_invented_attachment_key(self):
        path = self.root / "linked.pdf"
        path.write_bytes(b"%PDF-1.4 Linked content")
        (self.papers / "paper.pdf").write_bytes(path.read_bytes())
        self.export([{"Key": "ITEM0001", "Title": "Title", "File Attachments": str(path)}])
        data = self.prepare()
        self.assertIsNone(next(iter(data["sources"].values()))["attachment_key"])
        result = SourceRegistry(self.output, self.papers).resolve(self.context(data))
        self.assertIsNone(result["pdf_url"])
        self.assertIsNotNone(result["item_url"])

    def test_unknown_doc_identity_or_page_range_is_not_guessed(self):
        _, data, registry = self.one_source()
        context = self.context(data, pages="9-2")
        self.assertIsNone(registry.resolve(context)["pages"])
        context.text.doc.docname = "../../outside.pdf"
        self.assertIsNone(registry.resolve(context)["download"])

    def test_mismatched_manifest_is_rejected(self):
        _, _, registry = self.one_source()
        registry.manifest_path.write_text("interrupted replacement", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "registry and manifest disagree"):
            SourceRegistry(self.output, self.papers)

    def test_inline_links_use_only_exact_retrieved_citation_names(self):
        _, data, _ = self.one_source()
        context = self.context(data)
        answer = f"A supported claim ({context.text.name}). UnknownReference remains."
        linked = link_answer(answer, [context], 7)
        self.assertIn("[Source 1](#evidence-7-0)", linked)
        self.assertIn("UnknownReference remains", linked)
        self.assertEqual(link_answer(context.text.name + "0", [context], 7), context.text.name + "0")

    def test_missing_original_added_file_and_changed_manifest_are_explicit(self):
        source, data, registry = self.one_source()
        source.unlink()
        result = registry.resolve(self.context(data))
        self.assertIsNone(result["pdf_url"])
        self.assertIsNotNone(result["download"])
        (self.papers / "new.pdf").write_bytes(b"New file")
        with self.assertRaisesRegex(ValueError, "Corpus files changed"):
            registry.verify_corpus()
        registry.manifest_path.write_text("Changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Prepared sources changed"):
            registry.verify_corpus()

    @unittest.skipUnless(importlib.util.find_spec("paperqa"), "Install PaperQA for reader integration")
    def test_pinned_paperqa_reader_preserves_manifest_identity_without_api_calls(self):
        # Create Windows asyncio's internal socket pair before blocking network I/O.
        with asyncio.Runner() as runner, \
             patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "PQA_HOME": str(self.root / "pqa")}), \
             patch.object(socket.socket, "connect", side_effect=AssertionError("No network")) as network:
            import pymupdf
            import anyio
            from paperqa import Docs, Settings
            from paperqa_ui.compatibility import install_paperqa_fixes
            install_paperqa_fixes()
            from paperqa.agents.search import fetch_kwargs_from_manifest, maybe_get_manifest
            path = self.attachment()
            doc = pymupdf.open()
            for number in range(2):
                page = doc.new_page()
                page.insert_text((72, 72), f"Page {number + 1}: " + "Evidence about children's speech recognition. " * 8)
            doc.save(str(path) + ".new")
            doc.close()
            path.write_bytes(Path(str(path) + ".new").read_bytes())
            (self.papers / "paper.pdf").write_bytes(path.read_bytes())
            title = 'Trusted title: children’s “speech” — 日本語'
            self.export([{"Key": "ITEM0001", "Title": title, "Publication Year": "2024", "File Attachments": str(path)}])
            data = self.prepare()
            registry = SourceRegistry(self.output, self.papers)
            manifest = runner.run(maybe_get_manifest(anyio.Path(registry.manifest_path)))
            kwargs = fetch_kwargs_from_manifest("paper.pdf", manifest, "paper.pdf")
            settings = Settings(parsing={"defer_embedding": True})
            registry.configure(settings)
            first_index = settings.agent.index.name
            settings.embedding = "a-different-embedding-model"
            registry.configure(settings)
            self.assertNotEqual(settings.agent.index.name, first_index)
            docs = Docs()
            runner.run(docs.aadd(path=self.papers / "paper.pdf", settings=settings, **kwargs))
            parsed = next(iter(docs.docs.values()))
            self.assertEqual(parsed.docname, data["files"]["paper.pdf"]["docname"])
            self.assertEqual(parsed.dockey, data["files"]["paper.pdf"]["sha256"])
            self.assertIn(title, parsed.citation)
            self.assertTrue(all(registry.resolve(SimpleNamespace(text=text))["pdf_url"] for text in docs.texts))
            self.assertEqual(network.call_count, 0)


if __name__ == "__main__":
    unittest.main()
