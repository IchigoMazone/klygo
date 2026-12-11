"""Executable example for klygo.files.stat."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.txt"
    files.touch(p)
    assert files.stat(p).st_size == 0
print('OK: stat')
