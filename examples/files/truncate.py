"""Executable example for klygo.files.truncate."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "f.bin"
    files.write_bytes(p, b"abcd")
    files.truncate(p, 2)
    assert files.read_bytes(p) == b"ab"
print('OK: truncate')
