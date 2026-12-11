"""Executable example for klygo.files.iter_loads."""

from tempfile import TemporaryDirectory
from klygo import files

assert list(files.iter_loads('{"a":1}\n', format="jsonl")) == [{"a": 1}]
print('OK: iter_loads')
