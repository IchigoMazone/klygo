"""Executable example for klygo.files.verify_hash."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.bin"
    files.write_bytes(p, b"abc")
    assert files.verify_hash(p, files.hash(p)) is True
print('OK: verify_hash')
