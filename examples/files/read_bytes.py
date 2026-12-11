"""Executable example for klygo.files.read_bytes."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "b.bin"
    files.write_bytes(p, b"hi")
    assert files.read_bytes(p) == b"hi"
print('OK: read_bytes')
