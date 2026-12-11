"""Executable example for klygo.files.open."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "o.txt"
    with files.open(p, "w") as f:
        f.write("hi")
print('OK: open')
