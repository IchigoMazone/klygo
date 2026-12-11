"""Executable example for klygo.files.is_empty."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "e.txt"
    files.touch(p)
    assert files.is_empty(p) is True
print('OK: is_empty')
