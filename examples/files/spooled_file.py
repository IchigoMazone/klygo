"""Executable example for klygo.files.spooled_file."""

from tempfile import TemporaryDirectory
from klygo import files

with files.spooled_file() as s:
    s.write(b"hi")
print('OK: spooled_file')
