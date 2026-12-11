"""Executable example for klygo.files.hardlink."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    t, l = files.path(d) / "t.txt", files.path(d) / "h.txt"
    files.touch(t)
    files.hardlink(t, l)
    assert files.same_file(t, l)
print('OK: hardlink')
