"""Executable example for klygo.files.sync."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    s, t = files.path(d) / "s", files.path(d) / "t"
    files.touch(s / "a.txt")
    res = files.sync(s, t)
    assert res["copied"] == 1
print('OK: sync')
