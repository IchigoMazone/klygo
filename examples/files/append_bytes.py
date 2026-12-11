"""Executable example for klygo.files.append_bytes."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "b.bin"
    files.write_bytes(p, b"a")
    files.append_bytes(p, b"b")
    assert files.read_bytes(p) == b"ab"
print('OK: append_bytes')
