# `files.expanduser`

```python
files.expanduser(value: 'PathInput') -> 'Path'
```

Expand a leading ``~`` or ``~user`` component in ``value``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.expanduser(...)`.

## Example

See [`expanduser.py`](../../../examples/files/expanduser.py) for an executable example.
