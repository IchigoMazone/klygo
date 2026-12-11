"""Executable example for klygo.files.group."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.txt"
    files.touch(p)
    files.group(p)
print('OK: group')
