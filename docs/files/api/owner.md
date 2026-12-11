# `files.owner`

```python
files.owner(path: 'PathInput') -> 'Optional[str]'
```

Return the owner username of ``path``, or ``None`` when unsupported.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.owner(...)`.

## Example

See [`owner.py`](../../../examples/files/owner.py) for an executable example.
