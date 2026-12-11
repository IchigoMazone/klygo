# `files.hardlink`

```python
files.hardlink(target: 'PathInput', link_path: 'PathInput', *, overwrite: 'bool' = False) -> 'Path'
```

Create a hard link at ``link_path`` pointing to existing file ``target``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.hardlink(...)`.

## Example

See [`hardlink.py`](../../../examples/files/hardlink.py) for an executable example.
