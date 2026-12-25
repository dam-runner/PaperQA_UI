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

from load_json_to_sqlite import import_metadata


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
            "PQA_HOME": str(self.root / "pqa"),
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


if __name__ == "__main__":
    unittest.main()
