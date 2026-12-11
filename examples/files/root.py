"""Executable example for klygo.files.root."""

from tempfile import TemporaryDirectory
from klygo import files

assert isinstance(files.root("a/b"), str)
print('OK: root')
