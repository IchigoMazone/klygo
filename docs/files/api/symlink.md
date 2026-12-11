# `files.symlink`

```python
files.symlink(target: 'PathInput', link_path: 'PathInput', *, target_is_directory: 'Optional[bool]' = None, overwrite: 'bool' = False) -> 'Path'
```

Create a symbolic link at ``link_path`` pointing to ``target``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.symlink(...)`.

## Example

See [`symlink.py`](../../../examples/files/symlink.py) for an executable example.
