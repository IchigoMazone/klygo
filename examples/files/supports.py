"""Executable example for klygo.files.supports."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.supports("json", "loads") is True
print('OK: supports')
