"""Executable example for klygo.files.is_mount."""

from tempfile import TemporaryDirectory
from klygo import files

assert isinstance(files.is_mount("."), bool)
print('OK: is_mount')
