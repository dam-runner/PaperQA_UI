"""Offline Streamlit smoke/regression tests against synthetic library data."""

import importlib.util
import json
import os
from pathlib import Path
import socket
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from paperqa_ui.legacy_import import import_metadata


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install requirements.txt for app checks")
class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.environment = patch.dict(os.environ, {
            "OPENAI_API_KEY": "offline-test-placeholder",
            "PAPERS_PATH": str(self.root),
            "ZOTERO_SOURCES_PATH": str(self.root / "sources.json"),
            "ZOTERO_CATALOG_PATH": str(self.root / "no-catalog.json"),
            "PQA_HOME": str(self.root / "pqa"),
            "PQA_INDEX_DIRECTORY": str(self.root / "indexes"),
            "MPLCONFIGDIR": str(self.root / "matplotlib"),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("Offline tests cannot access the network"))
        self.connect = self.network.start()
        self.addCleanup(self.network.stop)
        self.addCleanup(self.assert_no_network)
        from streamlit.testing.v1 import AppTest
        self.AppTest = AppTest
        # Streamlit caches read connections; close them before Windows removes fixtures.
        self.connections = []
        original_connect = sqlite3.connect

        def track_connection(*args, **kwargs):
            connection = original_connect(*args, **kwargs)
            self.connections.append(connection)
            return connection

        connections_patch = patch.object(sqlite3, "connect", side_effect=track_connection)
        connections_patch.start()
        self.addCleanup(connections_patch.stop)
        self.addCleanup(self.close_connections)

    def close_connections(self):
        for connection in self.connections:
            connection.close()

    def assert_no_network(self):
        self.assertEqual(self.connect.call_count, 0, "An offline check attempted network access")

    def assert_healthy(self, app):
        self.assertEqual(len(app.exception), 0, [error.message for error in app.exception])

    def dashboard(self, records=None):
        script = self.root / "app.py"
        script.write_text((ROOT / "papers_dashboard/app.py").read_text(encoding="utf-8"), encoding="utf-8")
        if records is not None:
            source = self.root / "metadata.json"
            source.write_text(json.dumps(records), encoding="utf-8")
            import_metadata(source, self.root / "asr_papers.db")
        app = self.AppTest.from_file(str(script), default_timeout=30).run()
        self.assert_healthy(app)
        return app

    def paper_list(self, app):
        app.sidebar.radio[0].set_value("Paper List").run()
        self.assert_healthy(app)
        return app

    def test_missing_database_does_not_create_empty_file(self):
        app = self.dashboard()
        self.assertEqual(len(app.error), 1)
        self.assertFalse((self.root / "asr_papers.db").exists())

    def test_empty_library_has_actionable_message(self):
        app = self.dashboard([])
        self.assertIn("No papers", app.info[0].value)

    def test_filters_include_undated_and_search_literal_punctuation(self):
        app = self.paper_list(self.dashboard([
            {"title": "One", "year": 2024, "abstract": "C++ [pilot]", "citation_count": 0},
            {"title": "Two", "year": 2025, "abstract": "comparison"},
            {"title": "Undated", "abstract": "no year"},
        ]))
        self.assertIn("Found 3 of 3", app.markdown[0].value)
        app.sidebar.checkbox[0].uncheck().run()
        self.assert_healthy(app)
        self.assertIn("Found 2 of 3", app.markdown[0].value)
        app.sidebar.text_input[0].input("[").run()
        self.assert_healthy(app)
        self.assertIn("Found 1 of 3", app.markdown[0].value)
        app.sidebar.text_input[0].input(".*").run()
        self.assert_healthy(app)
        self.assertIn("Found 0 of 3", app.markdown[0].value)

    def test_single_year_preserves_unknown_counts_and_escapes_html(self):
        app = self.paper_list(self.dashboard([
            {"title": "<script>alert(1)</script>", "year": 2024,
             "abstract": "<script>bad()</script> " * 10,
             "url": 'https://example.test/" onclick="bad()',
             "citation_count": 0},
            {"title": "Unknown count", "year": 2024},
        ]))
        markup = app.get("iframe")[0].proto.srcdoc
        self.assertIn("&lt;script&gt;", markup)
        self.assertNotIn("<script>alert", markup)
        self.assertNotIn('href="https://example.test/" onclick=', markup)
        # Inspect the user-facing table: missing counts are blank, rather than zero.
        self.assertEqual(markup.count("<td>0</td>"), 1)
        self.assertEqual(len(app.sidebar.slider), 0)
        app.sidebar.radio[0].set_value("Charts").run()
        self.assert_healthy(app)
        self.assertTrue(any("1 papers missing citation_count" in caption.value for caption in app.caption))

    def test_all_unknown_years_remain_browsable(self):
        app = self.paper_list(self.dashboard([{"title": "Undated"}]))
        self.assertIn("Found 1 of 1", app.markdown[0].value)
        app.sidebar.checkbox[0].uncheck().run()
        self.assert_healthy(app)
        self.assertIn("Found 0 of 1", app.markdown[0].value)

    @unittest.skipUnless(importlib.util.find_spec("paperqa"), "Install paper-qa for chat checks")
    def test_chat_profiles_and_custom_settings_use_real_schema(self):
        app = self.AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assert_healthy(app)
        self.assertEqual(app.sidebar.selectbox[0].value, "fast")
        self.assertFalse(app.sidebar.checkbox[0].value)
        app.sidebar.selectbox[0].set_value("high_quality").run()
        self.assertTrue(any("Evidence passages: 20" in caption.value for caption in app.caption))
        app.sidebar.selectbox[0].set_value("fast").run()
        self.assert_healthy(app)
        self.assertTrue(any("Evidence passages: 5" in caption.value for caption in app.caption))
        app.sidebar.selectbox[0].set_value("Custom").run()
        self.assert_healthy(app)
        self.assertEqual(len(app.sidebar.number_input), 5)
        app.sidebar.number_input[0].set_value(500).run()
        self.assert_healthy(app)
        self.assertLess(app.sidebar.number_input[1].value, 500)

    @unittest.skipUnless(importlib.util.find_spec("paperqa"), "Install PaperQA for citation rendering")
    def test_collection_scope_is_applied_before_query_and_core_is_default(self):
        from paperqa_ui.zotero import catalog_records, make_registry, publish_collection
        source = self.root / "original.pdf"
        source.write_bytes(b"%PDF-1.4 Synthetic evidence")
        client = SimpleNamespace(attachment_path=lambda key: source)
        profiles = {}
        for key, label in [("COLL0001", "Core Research"), ("COLL0002", "Related Research")]:
            rows = {"ITEM0001": {"key": "ITEM0001", "data": {"title": label, "itemType": "journalArticle"}},
                    "ATT00001": {"key": "ATT00001", "data": {"itemType": "attachment", "contentType": "application/pdf", "parentItem": "ITEM0001"}}}
            directory = self.root / key
            items, sources = catalog_records(rows, client, {})
            registry = make_registry(items, sources, directory, {"type": "user", "id": "personal"}, {"key": key, "name": label}, rows)
            publish_collection(registry, directory, rows)
            profiles[key] = {"label": label, "papers_directory": str(directory / "papers"), "sources_path": str(directory / "sources.json")}
        catalog = self.root / "catalog.json"
        catalog.write_text(json.dumps({"schema_version": 1, "profiles": profiles}), encoding="utf-8")
        response = SimpleNamespace(session=SimpleNamespace(formatted_answer="A test answer", contexts=[], cost=0.0))
        with patch.dict(os.environ, {"ZOTERO_CATALOG_PATH": str(catalog)}), patch("paperqa.ask", return_value=response) as ask:
            app = self.AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            self.assert_healthy(app)
            self.assertEqual(app.sidebar.selectbox[1].value, "COLL0001")
            app.sidebar.checkbox[0].check().run()
            app.text_input[0].input("Test Core")
            app.button[0].click().run()
            self.assert_healthy(app)
            self.assertEqual(str(ask.call_args.kwargs["settings"].agent.index.paper_directory), profiles["COLL0001"]["papers_directory"])
            app.sidebar.selectbox[1].set_value("COLL0002").run()
            self.assert_healthy(app)
            self.assertFalse(any("Test Core" in element.value for element in app.markdown))
            app.text_input[0].input("Test Related")
            app.button[0].click().run()
            self.assert_healthy(app)
            self.assertEqual(str(ask.call_args.kwargs["settings"].agent.index.paper_directory), profiles["COLL0002"]["papers_directory"])
            app.sidebar.checkbox[0].uncheck().run()
            app.text_input[0].input("This needs a prepared index")
            app.button[0].click().run()
            self.assert_healthy(app)
            self.assertEqual(ask.call_count, 2)
            self.assertTrue(any("Index needs attention" in element.value for element in app.markdown))

    @unittest.skipUnless(importlib.util.find_spec("paperqa"), "Install PaperQA for citation rendering")
    def test_chat_renders_verified_attachment_links_and_separates_summary(self):
        import csv
        from paperqa_ui.sources import prepare_sources
        source = self.root / "storage/ATT00001/paper.pdf"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"%PDF-1.4 Synthetic test attachment")
        paper = self.root / "paper.pdf"
        paper.write_bytes(source.read_bytes())
        exported = self.root / "zotero.csv"
        with exported.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["Key", "Title", "File Attachments"])
            writer.writeheader()
            writer.writerow({"Key": "ITEM0001", "Title": "Verified source title", "File Attachments": str(source)})
        data = prepare_sources(exported, self.root, self.root / "sources.json", library_type="user", library_id="personal")
        file = data["files"]["paper.pdf"]
        doc = SimpleNamespace(docname=file["docname"], dockey=file["sha256"], citation="Trusted citation")
        context = SimpleNamespace(text=SimpleNamespace(name=f"{doc.docname} pages 2-2", doc=doc, text="Raw passage"), context="Generated summary")
        session = SimpleNamespace(formatted_answer=f"A claim ({context.text.name}).", contexts=[context], cost=0.0)
        with patch("paperqa.ask", return_value=SimpleNamespace(session=session)) as ask:
            app = self.AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
            self.assert_healthy(app)
            app.sidebar.checkbox[0].check().run()
            app.text_input[0].input("A test question")
            app.button[0].click().run()
            self.assert_healthy(app)
            self.assertEqual(ask.call_count, 1)
            links = [element.proto.url for element in app.get("link_button")]
            self.assertIn("zotero://open-pdf/library/items/ATT00001?page=2", links)
            self.assertIn("zotero://select/library/items/ITEM0001", links)
            self.assertTrue(any("[Source 1](#evidence-0-0)" in element.value for element in app.markdown))
            self.assertTrue(any(element.value == "Generated evidence summary" for element in app.caption))
            self.assertEqual(len(app.get("download_button")), 1)


if __name__ == "__main__":
    unittest.main()
