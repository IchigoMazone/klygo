"""Executable example for klygo.files.formats."""

from tempfile import TemporaryDirectory
from klygo import files

assert "json" in files.formats()
print('OK: formats')
