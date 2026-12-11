"""Executable example for klygo.files.chmod."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "c.txt"
    files.touch(p)
    files.chmod(p, 0o644)
print('OK: chmod')
