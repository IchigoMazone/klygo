"""Executable example for klygo.files.drive."""

from tempfile import TemporaryDirectory
from klygo import files

assert isinstance(files.drive("a/b"), str)
print('OK: drive')
