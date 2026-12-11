"""Executable example for klygo.files.is_readable."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "a.txt"
    files.touch(p)
    assert files.is_readable(p) is True
print('OK: is_readable')
