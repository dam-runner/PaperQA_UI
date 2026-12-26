import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from paperqa_ui.legacy_import import import_metadata


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "metadata.json"
        self.database = self.root / "papers.db"

    def write_records(self, records):
        self.source.write_text(json.dumps(records), encoding="utf-8")

    def count(self):
        conn = sqlite3.connect(self.database)
        try:
            return conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        finally:
            conn.close()

    def test_repeat_import_preserves_no_doi_rows_and_zero_citations(self):
        self.write_records({
            "one": {"title": "No DOI", "citation_count": 0, "source_quality": 1.5},
            "two": {"title": "With DOI", "doi": "https://doi.org/10.1234/EXAMPLE"},
        })
        self.assertEqual(import_metadata(self.source, self.database)["inserted"], 2)
        before = self.database.read_bytes()
        result = import_metadata(self.source, self.database)
        self.assertEqual(result, {"read": 2, "inserted": 0, "skipped": 2})
        self.assertEqual(self.count(), 2)
        self.assertEqual(self.database.read_bytes(), before)
        conn = sqlite3.connect(self.database)
        try:
            self.assertEqual(conn.execute("SELECT citation_count FROM papers WHERE title='No DOI'").fetchone(), (0,))
        finally:
            conn.close()

    def test_conflict_rolls_back_other_new_records(self):
        self.write_records([{"title": "Existing", "year": 2024}])
        import_metadata(self.source, self.database)
        self.write_records([{"title": "New"}, {"title": "Existing", "year": 2025}])
        with self.assertRaisesRegex(ValueError, "Conflicting or ambiguous"):
            import_metadata(self.source, self.database)
        self.assertEqual(self.count(), 1)

    def test_dry_run_uses_copy_and_never_creates_target(self):
        self.write_records([{"title": "First"}])
        self.assertEqual(import_metadata(self.source, self.database, dry_run=True)["inserted"], 1)
        self.assertFalse(self.database.exists())
        import_metadata(self.source, self.database)
        before = self.database.read_bytes()
        self.write_records([{"title": "Second"}])
        self.assertEqual(import_metadata(self.source, self.database, dry_run=True)["inserted"], 1)
        self.assertEqual(self.database.read_bytes(), before)

    def test_duplicate_titles_with_different_metadata_require_reconciliation(self):
        self.write_records([{"title": "Shared title", "authors": ["Author One"]}])
        import_metadata(self.source, self.database)
        self.write_records([{"title": "Shared title", "authors": ["Author Two"]}])
        with self.assertRaisesRegex(ValueError, "Conflicting or ambiguous"):
            import_metadata(self.source, self.database)
        self.assertEqual(self.count(), 1)

    def test_invalid_export_is_rejected_before_creating_database(self):
        for records in ([{"year": 2024}], ["not a record"], "invalid"):
            with self.subTest(records=records):
                self.write_records(records)
                with self.assertRaises(ValueError):
                    import_metadata(self.source, self.database)
                self.assertFalse(self.database.exists())


if __name__ == "__main__":
    unittest.main()
