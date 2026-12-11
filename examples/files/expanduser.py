"""Executable example for klygo.files.expanduser."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.expanduser("~") is not None
print('OK: expanduser')
