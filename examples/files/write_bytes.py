"""Executable example for klygo.files.write_bytes."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "b.bin"
    assert files.write_bytes(p, b"hi") == 2
print('OK: write_bytes')
