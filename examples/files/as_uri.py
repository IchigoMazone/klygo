"""Executable example for klygo.files.as_uri."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.as_uri(".").startswith("file://")
print('OK: as_uri')
