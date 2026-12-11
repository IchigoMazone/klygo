"""Executable example for klygo.files.temp_dir."""

from tempfile import TemporaryDirectory
from klygo import files

with files.temp_dir() as d:
    assert files.is_dir(d)
print('OK: temp_dir')
