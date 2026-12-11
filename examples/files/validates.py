"""Executable example for klygo.files.validates."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.validates('{"a": 1}', format="json") is True
print('OK: validates')
