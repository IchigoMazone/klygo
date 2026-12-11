"""Executable example for klygo.files.mime_type."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.mime_type("a.json") == "application/json"
print('OK: mime_type')
