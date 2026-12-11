# `files.chown`

```python
files.chown(path: 'PathInput', user: 'Optional[int | str]' = None, group: 'Optional[int | str]' = None) -> 'Path'
```

Change file or directory owner/group where supported by the OS.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.chown(...)`.

## Example

See [`chown.py`](../../../examples/files/chown.py) for an executable example.
