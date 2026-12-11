"""Executable example for klygo.files.temp_root."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.is_dir(files.temp_root())
print('OK: temp_root')
