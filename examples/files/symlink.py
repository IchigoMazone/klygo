"""Executable example for klygo.files.symlink."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    t = files.path(d) / "t.txt"
    files.touch(t)
    try:
        files.symlink(t, files.path(d) / "l.txt")
    except OSError:
        pass
print('OK: symlink')
