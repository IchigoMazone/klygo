# `files.iter_save`

```python
files.iter_save(path: 'PathInput', data: 'Iterable[Any]', *, overwrite: 'bool' = False, atomic: 'bool' = True, format: 'Optional[str]' = None, verbose: 'bool' = False, **kwargs: 'Any') -> 'None'
```

Stream records/documents/lines into a file without collecting generators.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.iter_save(...)`.

## Example

See [`iter_save.py`](../../../examples/files/iter_save.py) for an executable example.
