"""Executable example for klygo.files.validate."""

from tempfile import TemporaryDirectory
from klygo import files

with TemporaryDirectory() as d:
    p = files.path(d) / "c.json"
    files.save(p, {"a": 1}, verbose=False)
    assert files.validate(p) is True
print('OK: validate')
