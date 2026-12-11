"""Executable example for klygo.files.append."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "r.jsonl"
    files.append(p, {"id": 1})
    assert len(list(files.iter_load(p))) == 1
print('OK: append')
