"""Credential loading uses temporary .env files and deliberately invalid keys."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.environment import load_environment


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / ".env"
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_load_only_allowed_key_without_interpolation_or_execution(self):
        self.path.write_text('# Local fixture\nGEMINI_API_KEY="FAKE_UNIT_TEST_KEY"\nOTHER_SECRET=ignored\n', encoding="utf-8")
        load_environment(self.path)
        self.assertEqual(os.environ["GEMINI_API_KEY"], "FAKE_UNIT_TEST_KEY")
        self.assertNotIn("OTHER_SECRET", os.environ)

    def test_existing_environment_takes_precedence(self):
        os.environ["GEMINI_API_KEY"] = "FAKE_ENV_KEY"
        self.path.write_text('GEMINI_API_KEY=FAKE_FILE_KEY\n', encoding="utf-8")
        load_environment(self.path)
        self.assertEqual(os.environ["GEMINI_API_KEY"], "FAKE_ENV_KEY")

    def test_missing_placeholder_empty_and_comments_never_provide_a_key(self):
        load_environment(self.path)
        for text in ('GEMINI_API_KEY=YOUR_GEMINI_API_KEY\n', 'GEMINI_API_KEY=\n', '# comment\n'):
            self.path.write_text(text, encoding="utf-8")
            load_environment(self.path)
            self.assertNotIn("GEMINI_API_KEY", os.environ)

    def test_quoted_key_export_bom_and_duplicate_rejection(self):
        self.path.write_text("export GEMINI_API_KEY='FAKE_QUOTED_KEY'\n", encoding="utf-8-sig")
        load_environment(self.path)
        self.assertEqual(os.environ["GEMINI_API_KEY"], "FAKE_QUOTED_KEY")
        os.environ.clear()
        self.path.write_text('GEMINI_API_KEY=FIRST\nGEMINI_API_KEY=SECOND\n', encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            load_environment(self.path)
        self.assertNotIn("FIRST", str(caught.exception))
        self.assertNotIn("SECOND", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
