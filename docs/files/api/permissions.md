# `files.permissions`

```python
files.permissions(path: 'PathInput') -> 'str'
```

Return octal permission string (e.g. ``'0644'``) for ``path``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.permissions(...)`.

## Example

See [`permissions.py`](../../../examples/files/permissions.py) for an executable example.
