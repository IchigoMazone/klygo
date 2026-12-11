"""Executable example for klygo.files.temp_file."""

from tempfile import TemporaryDirectory
from klygo import files

with files.temp_file() as f:
    f.write(b"hi")
print('OK: temp_file')
