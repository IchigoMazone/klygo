"""Executable example for klygo.files.parts."""

from tempfile import TemporaryDirectory
from klygo import files

assert "b.jpg" in files.parts("a/b.jpg")
print('OK: parts')
