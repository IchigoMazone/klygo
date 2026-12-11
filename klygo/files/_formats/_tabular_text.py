"""Handlers for CSV, Text/Markdown/Log, INI/CFG/Properties, and ENV formats."""

from __future__ import annotations

import configparser
import csv
import io
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from ._base import FormatHandler

_CSV_DIALECT_OPTS = {
    "dialect", "delimiter", "quotechar", "escapechar", "doublequote",
    "skipinitialspace", "lineterminator", "quoting", "strict",
}
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INTERP_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def _csv_opts(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: kwargs[k] for k in _CSV_DIALECT_OPTS if k in kwargs and kwargs[k] is not None}


def _csv_iter_stream(stream: io.TextIOBase, **kwargs: Any) -> Iterator[Any]:
    as_dict = bool(kwargs.pop("as_dict", True))
    detect_dialect = bool(kwargs.pop("detect_dialect", False))
    fieldnames = kwargs.pop("fieldnames", None)
    restkey = kwargs.pop("restkey", None)
    restval = kwargs.pop("restval", None)
    opts = _csv_opts(kwargs)
    if detect_dialect and "dialect" not in opts:
        sample = stream.read(4096)
        stream.seek(0)
        if sample.strip():
            try:
                opts["dialect"] = csv.Sniffer().sniff(sample)
            except csv.Error:
                pass
    if as_dict:
        reader = csv.DictReader(
            stream,
            fieldnames=fieldnames,
            restkey=restkey,
            restval=restval,
            **opts,
        )
        for row in reader:
            yield dict(row)
    else:
        reader = csv.reader(stream, **opts)
        for row in reader:
            yield list(row)


def csv_iter_loads(data: str | bytes, **kwargs: Any) -> Iterator[Any]:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    text = data.decode(encoding, errors=errors) if isinstance(data, (bytes, bytearray)) else data
    return _csv_iter_stream(io.StringIO(text, newline=""), **kwargs)


def csv_loads(data: str | bytes, **kwargs: Any) -> List[Any]:
    return list(csv_iter_loads(data, **kwargs))


def csv_iter_load(path: Path, **kwargs: Any) -> Iterator[Any]:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")

    def _gen() -> Iterator[Any]:
        with path.open("r", encoding=encoding, errors=errors, newline="") as stream:
            yield from _csv_iter_stream(stream, **kwargs)

    return _gen()


def csv_load(path: Path, **kwargs: Any) -> List[Any]:
    return list(csv_iter_load(path, **kwargs))


def _csv_write_to_stream(
    stream: io.TextIOBase,
    data: Iterable[Any],
    *,
    write_header: bool = True,
    fieldnames: Optional[List[str]] = None,
    extrasaction: str = "raise",
    **kwargs: Any,
) -> None:
    opts = _csv_opts(kwargs)
    opts.setdefault("lineterminator", "\n")
    iterator = iter(data)
    try:
        first = next(iterator)
    except StopIteration:
        if write_header and fieldnames:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction=extrasaction, **opts)
            writer.writeheader()
        return

    if isinstance(first, dict):
        cols = list(fieldnames) if fieldnames is not None else list(first.keys())
        writer = csv.DictWriter(stream, fieldnames=cols, extrasaction=extrasaction, **opts)
        if write_header:
            writer.writeheader()
        writer.writerow(first)
        for row in iterator:
            writer.writerow(row)
    else:
        writer = csv.writer(stream, **opts)
        if write_header and fieldnames:
            writer.writerow(fieldnames)
        writer.writerow(first)
        for row in iterator:
            writer.writerow(row)


def csv_iter_dumps(data: Iterable[Any], **kwargs: Any) -> Iterator[str]:
    fieldnames = kwargs.pop("fieldnames", None)
    write_header = bool(kwargs.pop("header", True))
    extrasaction = str(kwargs.pop("extrasaction", "raise"))
    buf = io.StringIO(newline="")
    _csv_write_to_stream(
        buf,
        data,
        write_header=write_header,
        fieldnames=fieldnames,
        extrasaction=extrasaction,
        **kwargs,
    )
    text = buf.getvalue()
    if text:
        for line in text.splitlines(keepends=True):
            yield line


def csv_dumps(data: Iterable[Any], **kwargs: Any) -> str:
    return "".join(csv_iter_dumps(data, **kwargs))


def csv_iter_save(path: Path, data: Iterable[Any], **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    fieldnames = kwargs.pop("fieldnames", None)
    write_header = bool(kwargs.pop("header", True))
    extrasaction = str(kwargs.pop("extrasaction", "raise"))
    with path.open("w", encoding=encoding, errors=errors, newline="") as stream:
        _csv_write_to_stream(
            stream,
            data,
            write_header=write_header,
            fieldnames=fieldnames,
            extrasaction=extrasaction,
            **kwargs,
        )


def csv_save(path: Path, data: Any, **kwargs: Any) -> None:
    if not isinstance(data, (list, tuple)) and not hasattr(data, "__iter__") or isinstance(data, (dict, str, bytes)):
        data = [data]
    csv_iter_save(path, data, **kwargs)


def csv_append(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    fieldnames = kwargs.pop("fieldnames", None)
    extrasaction = str(kwargs.pop("extrasaction", "raise"))
    records = [data] if isinstance(data, (dict, str, bytes)) or not hasattr(data, "__iter__") else list(data)
    if not records:
        return

    existing_header: Optional[List[str]] = None
    has_existing = path.exists() and path.stat().st_size > 0
    if has_existing:
        with path.open("r", encoding=encoding, errors=errors, newline="") as probe:
            reader = csv.reader(probe, **_csv_opts(kwargs))
            existing_header = next(reader, None)

    if isinstance(records[0], dict):
        expected = existing_header or (list(fieldnames) if fieldnames else list(records[0].keys()))
        if existing_header is not None and fieldnames is not None and list(fieldnames) != existing_header:
            raise ValueError(f"CSV append schema mismatch: existing={existing_header}, requested={list(fieldnames)}")
        fieldnames = expected

    with path.open("a", encoding=encoding, errors=errors, newline="") as stream:
        _csv_write_to_stream(
            stream,
            records,
            write_header=not has_existing,
            fieldnames=fieldnames,
            extrasaction=extrasaction,
            **kwargs,
        )


def csv_validate(path: Path, **kwargs: Any) -> bool:
    for _ in csv_iter_load(path, **kwargs):
        pass
    return True


def csv_validates(data: str | bytes, **kwargs: Any) -> bool:
    for _ in csv_iter_loads(data, **kwargs):
        pass
    return True


# ---------------------------------------------------------------------------
# Text (txt, md, log)
# ---------------------------------------------------------------------------
def text_loads(data: str | bytes, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    as_lines = bool(kwargs.pop("as_lines", False))
    keepends = bool(kwargs.pop("keepends", False))
    text = data.decode(encoding, errors=errors) if isinstance(data, (bytes, bytearray)) else str(data)
    if as_lines:
        return text.splitlines(keepends=keepends)
    return text


def text_load(path: Path, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    newline = kwargs.pop("newline", None)
    as_lines = bool(kwargs.pop("as_lines", False))
    keepends = bool(kwargs.pop("keepends", False))
    with path.open("r", encoding=encoding, errors=errors, newline=newline) as stream:
        if as_lines:
            return [line if keepends else line.rstrip("\r\n") for line in stream]
        return stream.read()


def text_iter_loads(data: str | bytes, **kwargs: Any) -> Iterator[str]:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    keepends = bool(kwargs.pop("keepends", False))
    text = data.decode(encoding, errors=errors) if isinstance(data, (bytes, bytearray)) else str(data)
    for line in io.StringIO(text):
        yield line if keepends else line.rstrip("\r\n")


def text_iter_load(path: Path, **kwargs: Any) -> Iterator[str]:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    newline = kwargs.pop("newline", None)
    keepends = bool(kwargs.pop("keepends", False))

    def _gen() -> Iterator[str]:
        with path.open("r", encoding=encoding, errors=errors, newline=newline) as stream:
            for line in stream:
                yield line if keepends else line.rstrip("\r\n")

    return _gen()


def text_dumps(data: Any, **kwargs: Any) -> str:
    if isinstance(data, str):
        return data
    if isinstance(data, (list, tuple)):
        return ("\n".join(str(item) for item in data) + "\n") if data else ""
    return str(data)


def text_save(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    newline = kwargs.pop("newline", None)
    content = text_dumps(data)
    with path.open("w", encoding=encoding, errors=errors, newline=newline) as stream:
        stream.write(content)


def text_iter_dumps(data: Iterable[Any], **kwargs: Any) -> Iterator[str]:
    if isinstance(data, (str, bytes)):
        data = [data]
    for item in data:
        line = str(item)
        yield line if line.endswith("\n") else line + "\n"


def text_iter_save(path: Path, data: Iterable[Any], **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    newline = kwargs.pop("newline", None)
    with path.open("w", encoding=encoding, errors=errors, newline=newline) as stream:
        for line in text_iter_dumps(data):
            stream.write(line)


def text_append(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    newline = kwargs.pop("newline", None)
    with path.open("a", encoding=encoding, errors=errors, newline=newline) as stream:
        if isinstance(data, str):
            stream.write(data)
        else:
            for line in text_iter_dumps(data):
                stream.write(line)


def text_validate(path: Path, **kwargs: Any) -> bool:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    with path.open("r", encoding=encoding, errors=errors) as stream:
        for _ in stream:
            pass
    return True


def text_validates(data: str | bytes, **kwargs: Any) -> bool:
    text_loads(data, **kwargs)
    return True


# ---------------------------------------------------------------------------
# INI / CFG / Properties
# ---------------------------------------------------------------------------
def _make_config_parser(kwargs: Dict[str, Any]) -> configparser.ConfigParser:
    opts = {}
    for key in (
        "defaults", "dict_type", "allow_no_value", "delimiters", "comment_prefixes",
        "inline_comment_prefixes", "strict", "empty_lines_in_values", "default_section", "interpolation",
    ):
        if key in kwargs:
            opts[key] = kwargs[key]
    preserve_case = bool(kwargs.get("preserve_case", False))
    parser = configparser.ConfigParser(**opts)
    if preserve_case:
        parser.optionxform = str  # type: ignore[method-assign]
    return parser


def ini_loads(data: str | bytes, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    native = bool(kwargs.pop("native", False))
    text = data.decode(encoding) if isinstance(data, (bytes, bytearray)) else str(data)
    parser = _make_config_parser(kwargs)
    parser.read_string(text)
    if native:
        return parser
    return {section: dict(parser[section]) for section in parser.sections()}


def ini_load(path: Path, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    return ini_loads(path.read_text(encoding=encoding), **kwargs)


def ini_dumps(data: Any, **kwargs: Any) -> str:
    if isinstance(data, configparser.ConfigParser):
        parser = data
    else:
        parser = _make_config_parser(kwargs)
        parser.read_dict({k: {str(ik): "" if iv is None else str(iv) for ik, iv in v.items()} for k, v in data.items()})
    buf = io.StringIO()
    parser.write(buf)
    return buf.getvalue()


def ini_save(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    path.write_text(ini_dumps(data, **kwargs), encoding=encoding)


def ini_validate(path: Path, **kwargs: Any) -> bool:
    ini_load(path, native=True, **kwargs)
    return True


def ini_validates(data: str | bytes, **kwargs: Any) -> bool:
    ini_loads(data, native=True, **kwargs)
    return True


# ---------------------------------------------------------------------------
# ENV
# ---------------------------------------------------------------------------
def _unescape_env(value: str, quote_char: str) -> str:
    if quote_char == '"':
        return (
            value.replace("\\n", "\n")
            .replace("\\r", "\r")
            .replace("\\t", "\t")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
        )
    return value


def env_loads(data: str | bytes, **kwargs: Any) -> Dict[str, str]:
    encoding = kwargs.pop("encoding", "utf-8")
    interpolate = bool(kwargs.pop("interpolate", False))
    duplicate_policy = str(kwargs.pop("duplicate_policy", "override"))
    strict = bool(kwargs.pop("strict", False))
    text = data.decode(encoding) if isinstance(data, (bytes, bytearray)) else str(data)

    result: Dict[str, str] = {}
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        idx += 1
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            if strict:
                raise ValueError(f"Invalid .env line {idx}: missing '='")
            continue
        key_part, val_part = stripped.split("=", 1)
        key = key_part.strip()
        if strict and not _ENV_KEY_RE.match(key):
            raise ValueError(f"Invalid .env key {key!r} at line {idx}")
        val = val_part.lstrip()

        if val and val[0] in ("'", '"'):
            quote = val[0]
            rest = val[1:]
            collected = []
            closed = False
            while True:
                pos = 0
                while pos < len(rest):
                    ch = rest[pos]
                    if ch == "\\" and quote == '"' and pos + 1 < len(rest):
                        pos += 2
                        continue
                    if ch == quote:
                        collected.append(rest[:pos])
                        closed = True
                        break
                    pos += 1
                if closed:
                    break
                collected.append(rest)
                if idx >= len(lines):
                    if strict:
                        raise ValueError(f"Unterminated quote for key {key!r}")
                    break
                rest = lines[idx]
                idx += 1
            parsed_val = _unescape_env("\n".join(collected), quote)
        else:
            # Strip inline unquoted comment (` #...`)
            comment_idx = val.find(" #")
            if comment_idx != -1:
                val = val[:comment_idx]
            parsed_val = val.strip()

        if interpolate:
            parsed_val = _INTERP_RE.sub(
                lambda m: result.get(m.group(1) or m.group(2), ""),
                parsed_val,
            )

        if key in result:
            if duplicate_policy == "error":
                raise ValueError(f"Duplicate .env key {key!r}")
            if duplicate_policy == "first":
                continue
        result[key] = parsed_val
    return result


def env_load(path: Path, **kwargs: Any) -> Dict[str, str]:
    encoding = kwargs.pop("encoding", "utf-8")
    return env_loads(path.read_text(encoding=encoding), **kwargs)


def env_dumps(data: Dict[str, Any], **kwargs: Any) -> str:
    quote_all = bool(kwargs.pop("quote_all", False))
    lines = []
    for key, value in data.items():
        text_val = "" if value is None else str(value)
        if quote_all or any(ch in text_val for ch in (" ", "#", "\n", '"', "'")) or text_val != text_val.strip():
            escaped = (
                text_val.replace("\\", "\\\\")
                .replace('"', '\\"')
                .replace("\n", "\\n")
                .replace("\r", "\\r")
            )
            lines.append(f'{key}="{escaped}"')
        else:
            lines.append(f"{key}={text_val}")
    return ("\n".join(lines) + "\n") if lines else ""


def env_save(path: Path, data: Dict[str, Any], **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    path.write_text(env_dumps(data, **kwargs), encoding=encoding)


def env_validate(path: Path, **kwargs: Any) -> bool:
    kwargs.setdefault("strict", True)
    env_load(path, **kwargs)
    return True


def env_validates(data: str | bytes, **kwargs: Any) -> bool:
    kwargs.setdefault("strict", True)
    env_loads(data, **kwargs)
    return True


TABULAR_TEXT_HANDLERS = [
    FormatHandler(
        name="csv",
        extensions=(".csv",),
        binary=False,
        capabilities=frozenset({
            "load", "save", "loads", "dumps", "iter_load", "iter_save",
            "iter_loads", "iter_dumps", "append", "validate", "validates",
        }),
        load_fn=csv_load,
        save_fn=csv_save,
        loads_fn=csv_loads,
        dumps_fn=csv_dumps,
        iter_load_fn=csv_iter_load,
        iter_save_fn=csv_iter_save,
        iter_loads_fn=csv_iter_loads,
        iter_dumps_fn=csv_iter_dumps,
        append_fn=csv_append,
        validate_fn=csv_validate,
        validates_fn=csv_validates,
    ),
    FormatHandler(
        name="text",
        extensions=(".txt", ".md", ".log"),
        aliases=("txt", "markdown"),
        binary=False,
        capabilities=frozenset({
            "load", "save", "loads", "dumps", "iter_load", "iter_save",
            "iter_loads", "iter_dumps", "append", "validate", "validates",
        }),
        load_fn=text_load,
        save_fn=text_save,
        loads_fn=text_loads,
        dumps_fn=text_dumps,
        iter_load_fn=text_iter_load,
        iter_save_fn=text_iter_save,
        iter_loads_fn=text_iter_loads,
        iter_dumps_fn=text_iter_dumps,
        append_fn=text_append,
        validate_fn=text_validate,
        validates_fn=text_validates,
    ),
    FormatHandler(
        name="ini",
        extensions=(".ini", ".cfg", ".properties"),
        aliases=("cfg", "properties"),
        binary=False,
        capabilities=frozenset({"load", "save", "loads", "dumps", "validate", "validates", "native"}),
        load_fn=ini_load,
        save_fn=ini_save,
        loads_fn=ini_loads,
        dumps_fn=ini_dumps,
        validate_fn=ini_validate,
        validates_fn=ini_validates,
    ),
    FormatHandler(
        name="env",
        extensions=(".env",),
        aliases=("dotenv",),
        binary=False,
        capabilities=frozenset({"load", "save", "loads", "dumps", "validate", "validates"}),
        load_fn=env_load,
        save_fn=env_save,
        loads_fn=env_loads,
        dumps_fn=env_dumps,
        validate_fn=env_validate,
        validates_fn=env_validates,
    ),
]
