"""Executable example for klygo.files.owner."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.txt"
    files.touch(p)
    files.owner(p)
print('OK: owner')
