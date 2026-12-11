# `files.group`

```python
files.group(path: 'PathInput') -> 'Optional[str]'
```

Return the group name of ``path``, or ``None`` when unsupported.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.group(...)`.

## Example

See [`group.py`](../../../examples/files/group.py) for an executable example.
