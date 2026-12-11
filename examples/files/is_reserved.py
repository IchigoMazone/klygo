"""Executable example for klygo.files.is_reserved."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.is_reserved("COM1.txt", platform="windows") is True
print('OK: is_reserved')
