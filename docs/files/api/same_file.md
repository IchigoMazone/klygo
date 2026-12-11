# `files.same_file`

```python
files.same_file(path1: 'PathInput', path2: 'PathInput') -> 'bool'
```

Return whether ``path1`` and ``path2`` refer to the same underlying file.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.same_file(...)`.

## Example

See [`same_file.py`](../../../examples/files/same_file.py) for an executable example.
