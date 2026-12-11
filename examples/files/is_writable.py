"""Executable example for klygo.files.is_writable."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.txt"
    files.touch(p)
    assert files.is_writable(p) is True
print('OK: is_writable')
