"""Executable example for klygo.files.is_executable."""

from tempfile import TemporaryDirectory
from klygo import files

assert isinstance(files.is_executable("."), bool)
print('OK: is_executable')
