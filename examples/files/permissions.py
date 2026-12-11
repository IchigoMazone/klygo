"""Executable example for klygo.files.permissions."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.txt"
    files.touch(p)
    assert len(files.permissions(p)) == 4
print('OK: permissions')
