"""Executable example for klygo.files.loads."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.loads('{"a": 1}', format="json") == {"a": 1}
print('OK: loads')
