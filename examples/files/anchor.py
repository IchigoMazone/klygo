"""Executable example for klygo.files.anchor."""

from tempfile import TemporaryDirectory
from klygo import files

assert isinstance(files.anchor("a/b"), str)
print('OK: anchor')
