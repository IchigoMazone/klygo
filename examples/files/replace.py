"""Executable example for klygo.files.replace."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    a, b = files.path(d) / "a.txt", files.path(d) / "b.txt"
    files.write_bytes(a, b"1")
    files.replace(a, b)
    assert files.read_bytes(b) == b"1"
print('OK: replace')
