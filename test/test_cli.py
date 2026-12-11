"""Tests for unified ``klygo.cli`` router and subcommands."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from klygo.cli import main


class TestKlygoCLI(unittest.TestCase):
    def _run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(argv)
        return rc, buf.getvalue()

    def test_top_level_help_and_env_current(self):
        rc, out = self._run_cli(["--help"])
        self.assertEqual(rc, 0)
        self.assertIn("env", out)
        self.assertIn("files", out)
        self.assertIn("models", out)

        rc_env, out_env = self._run_cli(["env", "current"])
        self.assertEqual(rc_env, 0)
        self.assertEqual(json.loads(out_env)["type"], "system")

    def test_files_and_models_subcommands(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sample = Path(tmpdir) / "sample.json"
            sample.write_text('{"a": 1}', encoding="utf-8")

            rc_val, out_val = self._run_cli(["files", "validate", str(sample)])
            self.assertEqual(rc_val, 0)
            self.assertTrue(json.loads(out_val)["valid"])

            rc_fmt, out_fmt = self._run_cli(["files", "formats"])
            self.assertEqual(rc_fmt, 0)
            self.assertIn("jsonl", json.loads(out_fmt))

        rc_mod, out_mod = self._run_cli(["models", "list"])
        self.assertEqual(rc_mod, 0)
        self.assertIsInstance(json.loads(out_mod), list)


if __name__ == "__main__":
    unittest.main()
