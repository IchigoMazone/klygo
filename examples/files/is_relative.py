"""Executable example for klygo.files.is_relative."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.is_relative("a/b") is True
print('OK: is_relative')
