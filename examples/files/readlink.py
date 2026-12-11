"""Executable example for klygo.files.readlink."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    t, l = files.path(d) / "t.txt", files.path(d) / "l.txt"
    files.touch(t)
    try:
        files.symlink(t, l)
        assert files.readlink(l) == t
    except OSError:
        pass
print('OK: readlink')
