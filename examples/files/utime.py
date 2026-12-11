"""Executable example for klygo.files.utime."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "u.txt"
    files.touch(p)
    files.utime(p)
print('OK: utime')
