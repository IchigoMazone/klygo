"""Executable example for klygo.files.iter_save."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "r.jsonl"
    files.iter_save(p, [{"id": 1}], overwrite=True)
    assert len(list(files.iter_load(p))) == 1
print('OK: iter_save')
