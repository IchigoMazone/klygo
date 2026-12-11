"""Executable example for klygo.files.touch."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "t.txt"
    files.touch(p)
    assert files.is_file(p)
print('OK: touch')
