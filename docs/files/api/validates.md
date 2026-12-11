# `files.validates`

```python
files.validates(data: 'str | bytes', format: 'str' = 'json', **kwargs: 'Any') -> 'bool'
```

Validate in-memory payload syntax for ``format``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.validates(...)`.

## Example

See [`validates.py`](../../../examples/files/validates.py) for an executable example.
