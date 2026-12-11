"""Executable example for klygo.files.converts."""

from tempfile import TemporaryDirectory
from klygo import files

assert "a: 1" in files.converts('{"a": 1}', "json", "yaml")
print('OK: converts')
