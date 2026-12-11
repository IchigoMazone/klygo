"""Executable example for klygo.files.from_uri."""

from tempfile import TemporaryDirectory
from klygo import files

uri = files.as_uri(".")
assert files.from_uri(uri).exists()
print('OK: from_uri')
