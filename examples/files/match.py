"""Executable example for klygo.files.match."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.match("a/b.jpg", "*.jpg") is True
print('OK: match')
