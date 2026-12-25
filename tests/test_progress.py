import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.update_progress import publish_report, unique_keys


class ProgressPublisherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.report = self.root / "progress.json"

    def test_atomic_publish_validates_candidate_and_previous(self):
        self.report.write_text('{"report_revision":1}', encoding="utf-8")
        proposed = {"report_revision": 2, "summary": "Updated"}

        def validate(command, **kwargs):
            candidate = Path(command[2])
            self.assertEqual(candidate.parent, self.root)
            self.assertEqual(json.loads(candidate.read_bytes()), proposed)
            self.assertIn("--previous", command)
            self.assertEqual(self.report.read_text(), '{"report_revision":1}')
            return SimpleNamespace(returncode=0)

        with patch("tools.update_progress.subprocess.run", side_effect=validate):
            self.assertTrue(publish_report(proposed, Path("authorized-validator.py"), root=self.root))
        self.assertEqual(json.loads(self.report.read_bytes()), proposed)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_validator_rejection_preserves_exact_previous_bytes(self):
        before = b'{"report_revision":1}\n'
        self.report.write_bytes(before)
        with patch("tools.update_progress.subprocess.run", return_value=SimpleNamespace(returncode=1, stderr="revision conflict", stdout="")):
            with self.assertRaisesRegex(ValueError, "revision conflict"):
                publish_report({"report_revision": 1, "summary": "Changed"}, Path("validator.py"), root=self.root)
        self.assertEqual(self.report.read_bytes(), before)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_unchanged_report_is_not_refreshed(self):
        before = b'{"report_revision":1}\n'
        self.report.write_bytes(before)
        with patch("tools.update_progress.subprocess.run") as validator:
            self.assertFalse(publish_report({"report_revision": 1}, Path("validator.py"), root=self.root))
            validator.assert_not_called()
        self.assertEqual(self.report.read_bytes(), before)

    def test_another_writer_is_not_overwritten_during_validation(self):
        self.report.write_text('{"report_revision":1}', encoding="utf-8")

        def changed(command, **kwargs):
            self.report.write_text('{"report_revision":3}', encoding="utf-8")
            return SimpleNamespace(returncode=0)

        with patch("tools.update_progress.subprocess.run", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "changed during validation"):
                publish_report({"report_revision": 2}, Path("validator.py"), root=self.root)
        self.assertEqual(json.loads(self.report.read_bytes())["report_revision"], 3)

    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            json.loads('{"schema_version":"2.0","schema_version":"1.0"}', object_pairs_hook=unique_keys)


if __name__ == "__main__":
    unittest.main()
