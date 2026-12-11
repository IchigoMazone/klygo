"""Executable example for klygo.files.temp_path."""

from tempfile import TemporaryDirectory
from klygo import files

p = files.temp_path(suffix=".txt")
assert files.is_file(p)
files.remove(p)
print('OK: temp_path')
