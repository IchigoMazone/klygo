"""Executable example for klygo.files.expandvars."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.expandvars("a/b").name == "b"
print('OK: expandvars')
