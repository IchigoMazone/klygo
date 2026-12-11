"""Executable example for klygo.files.disk_usage."""

from tempfile import TemporaryDirectory
from klygo import files

assert files.disk_usage(".")["total"] > 0
print('OK: disk_usage')
