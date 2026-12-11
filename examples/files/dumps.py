"""Executable example for klygo.files.dumps."""

from tempfile import TemporaryDirectory
from klygo import files

assert "a" in files.dumps({"a": 1}, format="json", indent=None)
print('OK: dumps')
