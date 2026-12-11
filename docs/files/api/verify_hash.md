# `files.verify_hash`

```python
files.verify_hash(path: 'PathInput', expected: 'str', algorithm: 'str' = 'sha256', *, length: 'Optional[int]' = None) -> 'bool'
```

Return whether ``path`` matches the ``expected`` hex checksum.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.verify_hash(...)`.

## Example

See [`verify_hash.py`](../../../examples/files/verify_hash.py) for an executable example.
