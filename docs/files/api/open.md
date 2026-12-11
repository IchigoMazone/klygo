# `files.open`

```python
files.open(path: 'PathInput', mode: 'str' = 'r', *, buffering: 'int' = -1, encoding: 'Optional[str]' = None, errors: 'Optional[str]' = None, newline: 'Optional[str]' = None) -> 'Any'
```

Open a file using built-in ``open`` with UTF-8 default for text modes.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.open(...)`.

## Example

See [`open.py`](../../../examples/files/open.py) for an executable example.
