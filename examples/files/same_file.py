"""Executable example for klygo.files.same_file."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.txt"
    files.touch(p)
    assert files.same_file(p, p) is True
print('OK: same_file')
