"""Executable example for klygo.files.iter_dumps."""

from tempfile import TemporaryDirectory
from klygo import files

assert "".join(files.iter_dumps([{"a": 1}], format="jsonl")).strip() == '{"a": 1}'
print('OK: iter_dumps')
