# `files.validate`

```python
files.validate(path: 'PathInput', *, format: 'Optional[str]' = None, **kwargs: 'Any') -> 'bool'
```

Validate file syntax according to its inferred or explicit format.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.validate(...)`.

## Example

See [`validate.py`](../../../examples/files/validate.py) for an executable example.
