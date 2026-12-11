"""Executable example for klygo.files.memory_stream."""

from tempfile import TemporaryDirectory
from klygo import files

s = files.memory_stream("hi")
assert s.read() == "hi"
print('OK: memory_stream')
