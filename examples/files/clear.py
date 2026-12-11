"""Executable example for klygo.files.clear."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "sub"
    files.touch(p / "a.txt")
    files.clear(p)
    assert files.is_empty(p)
print('OK: clear')
