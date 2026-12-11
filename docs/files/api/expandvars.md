# `files.expandvars`

```python
files.expandvars(value: 'PathInput') -> 'Path'
```

Expand environment variables such as ``$HOME`` or ``%USERPROFILE%``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.expandvars(...)`.

## Example

See [`expandvars.py`](../../../examples/files/expandvars.py) for an executable example.
