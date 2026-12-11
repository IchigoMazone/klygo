"""Executable example for klygo.files.is_junction."""

from tempfile import TemporaryDirectory
from klygo import files

assert isinstance(files.is_junction("."), bool)
print('OK: is_junction')
