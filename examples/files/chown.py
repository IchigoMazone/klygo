"""Executable example for klygo.files.chown."""

from tempfile import TemporaryDirectory
from klygo import files

import os
if os.name != "nt":
    with TemporaryDirectory() as d:
        p = files.path(d) / "c.txt"
        files.touch(p)
        files.chown(p, os.getuid(), os.getgid())
print('OK: chown')
