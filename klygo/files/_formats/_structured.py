"""Handlers for JSON, JSONL, YAML, TOML, XML, and Pickle formats."""

from __future__ import annotations

import io
import json
import pickle
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional

import yaml

from ._base import FormatHandler


_JSON_LOAD_OPTS = {
    "cls", "object_hook", "object_pairs_hook", "parse_float", "parse_int", "parse_constant", "strict",
}
_JSON_DUMP_OPTS = {
    "skipkeys", "ensure_ascii", "check_circular", "allow_nan", "cls", "indent", "separators", "default", "sort_keys",
}
_YAML_DUMP_OPTS = {
    "default_style", "default_flow_style", "canonical", "indent", "width",
    "allow_unicode", "line_break", "explicit_start", "explicit_end", "version", "tags", "sort_keys",
}
_XML_UNSAFE_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _split_opts(kwargs: Dict[str, Any], allowed: set[str]) -> Dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k in allowed and v is not None}


def _reject_unsafe_xml(text: str) -> None:
    if _XML_UNSAFE_RE.search(text):
        raise ValueError("XML input containing DOCTYPE or ENTITY declarations is rejected for safety.")


def _xml_to_data(element: ET.Element) -> Dict[str, Any]:
    children = list(element)
    if not children and not element.attrib:
        return {element.tag: element.text.strip() if element.text else ""}
    result: Dict[str, Any] = {f"@{key}": value for key, value in element.attrib.items()}
    if element.text and element.text.strip():
        result["#text"] = element.text.strip()
    for child in children:
        child_data = _xml_to_data(child)
        for key, value in child_data.items():
            if key in result:
                if not isinstance(result[key], list):
                    result[key] = [result[key]]
                result[key].append(value)
            else:
                result[key] = value
    return {element.tag: result}


def _data_to_xml(tag: str, value: Any) -> ET.Element:
    element = ET.Element(tag)
    if isinstance(value, dict):
        for key, item in value.items():
            if key.startswith("@"):
                element.set(key[1:], str(item))
            elif key == "#text":
                element.text = str(item)
            elif isinstance(item, list):
                for entry in item:
                    element.append(_data_to_xml(key, entry))
            else:
                element.append(_data_to_xml(key, item))
    else:
        element.text = str(value)
    return element


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------
def json_loads(data: str | bytes, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    text = data.decode(encoding, errors=errors) if isinstance(data, (bytes, bytearray)) else data
    return json.loads(text, **_split_opts(kwargs, _JSON_LOAD_OPTS))


def json_dumps(data: Any, **kwargs: Any) -> str:
    opts = _split_opts(kwargs, _JSON_DUMP_OPTS)
    opts.setdefault("indent", 4)
    opts.setdefault("ensure_ascii", False)
    return json.dumps(data, **opts)


def json_load(path: Path, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    with path.open("r", encoding=encoding, errors=errors) as stream:
        return json.load(stream, **_split_opts(kwargs, _JSON_LOAD_OPTS))


def json_save(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    opts = _split_opts(kwargs, _JSON_DUMP_OPTS)
    opts.setdefault("indent", 4)
    opts.setdefault("ensure_ascii", False)
    with path.open("w", encoding=encoding, errors=errors) as stream:
        json.dump(data, stream, **opts)


def json_iter_dumps(data: Any, **kwargs: Any) -> Iterator[str]:
    opts = _split_opts(kwargs, _JSON_DUMP_OPTS)
    opts.setdefault("ensure_ascii", False)
    encoder = json.JSONEncoder(**opts)
    return encoder.iterencode(data)


def json_validate(path: Path, **kwargs: Any) -> bool:
    json_load(path, **kwargs)
    return True


def json_validates(data: str | bytes, **kwargs: Any) -> bool:
    json_loads(data, **kwargs)
    return True


# ---------------------------------------------------------------------------
# JSONL
# ---------------------------------------------------------------------------
def _jsonl_iter_lines(lines: Iterable[str], *, skip_empty: bool = True, on_error: str = "raise", **kwargs: Any) -> Iterator[Any]:
    load_opts = _split_opts(kwargs, _JSON_LOAD_OPTS)
    for idx, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            if skip_empty:
                continue
            if on_error == "skip":
                continue
            raise ValueError(f"Empty JSONL line at line {idx}")
        try:
            yield json.loads(line, **load_opts)
        except json.JSONDecodeError:
            if on_error == "skip":
                continue
            raise


def jsonl_iter_loads(data: str | bytes, **kwargs: Any) -> Iterator[Any]:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    skip_empty = bool(kwargs.pop("skip_empty", True))
    on_error = str(kwargs.pop("on_error", "raise"))
    text = data.decode(encoding, errors=errors) if isinstance(data, (bytes, bytearray)) else data
    return _jsonl_iter_lines(io.StringIO(text), skip_empty=skip_empty, on_error=on_error, **kwargs)


def jsonl_loads(data: str | bytes, **kwargs: Any) -> list[Any]:
    return list(jsonl_iter_loads(data, **kwargs))


def jsonl_iter_load(path: Path, **kwargs: Any) -> Iterator[Any]:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    skip_empty = bool(kwargs.pop("skip_empty", True))
    on_error = str(kwargs.pop("on_error", "raise"))
    load_opts = _split_opts(kwargs, _JSON_LOAD_OPTS)

    def _gen() -> Iterator[Any]:
        with path.open("r", encoding=encoding, errors=errors) as stream:
            yield from _jsonl_iter_lines(stream, skip_empty=skip_empty, on_error=on_error, **load_opts)

    return _gen()


def jsonl_load(path: Path, **kwargs: Any) -> list[Any]:
    return list(jsonl_iter_load(path, **kwargs))


def jsonl_iter_dumps(data: Iterable[Any], **kwargs: Any) -> Iterator[str]:
    opts = _split_opts(kwargs, _JSON_DUMP_OPTS)
    opts.pop("indent", None)
    opts.setdefault("ensure_ascii", False)
    for item in data:
        yield json.dumps(item, **opts) + "\n"


def jsonl_dumps(data: Iterable[Any], **kwargs: Any) -> str:
    if isinstance(data, (dict, str, bytes)):
        data = [data]
    return "".join(jsonl_iter_dumps(data, **kwargs))


def jsonl_iter_save(path: Path, data: Iterable[Any], **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    with path.open("w", encoding=encoding, errors=errors, newline="\n") as stream:
        for chunk in jsonl_iter_dumps(data, **kwargs):
            stream.write(chunk)


def jsonl_save(path: Path, data: Any, **kwargs: Any) -> None:
    if not isinstance(data, (list, tuple)) and not hasattr(data, "__iter__") or isinstance(data, (dict, str, bytes)):
        data = [data]
    jsonl_iter_save(path, data, **kwargs)


def jsonl_append(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    errors = kwargs.pop("errors", "strict")
    records = [data] if isinstance(data, (dict, str, bytes)) or not hasattr(data, "__iter__") else data
    needs_leading_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as probe:
            probe.seek(-1, 2)
            needs_leading_newline = probe.read(1) not in (b"\n", b"\r")
    with path.open("a", encoding=encoding, errors=errors, newline="\n") as stream:
        if needs_leading_newline:
            stream.write("\n")
        for chunk in jsonl_iter_dumps(records, **kwargs):
            stream.write(chunk)


def jsonl_validate(path: Path, **kwargs: Any) -> bool:
    for _ in jsonl_iter_load(path, **kwargs):
        pass
    return True


def jsonl_validates(data: str | bytes, **kwargs: Any) -> bool:
    for _ in jsonl_iter_loads(data, **kwargs):
        pass
    return True


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------
def yaml_loads(data: str | bytes, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    text = data.decode(encoding) if isinstance(data, (bytes, bytearray)) else data
    return yaml.safe_load(text)


def yaml_load(path: Path, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    with path.open("r", encoding=encoding) as stream:
        return yaml.safe_load(stream)


def yaml_iter_loads(data: str | bytes, **kwargs: Any) -> Iterator[Any]:
    encoding = kwargs.pop("encoding", "utf-8")
    text = data.decode(encoding) if isinstance(data, (bytes, bytearray)) else data
    return yaml.safe_load_all(io.StringIO(text))


def yaml_iter_load(path: Path, **kwargs: Any) -> Iterator[Any]:
    encoding = kwargs.pop("encoding", "utf-8")

    def _gen() -> Iterator[Any]:
        with path.open("r", encoding=encoding) as stream:
            yield from yaml.safe_load_all(stream)

    return _gen()


def yaml_dumps(data: Any, **kwargs: Any) -> str:
    opts = _split_opts(kwargs, _YAML_DUMP_OPTS)
    opts.setdefault("sort_keys", False)
    opts.setdefault("allow_unicode", True)
    return yaml.safe_dump(data, **opts)


def yaml_save(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    opts = _split_opts(kwargs, _YAML_DUMP_OPTS)
    opts.setdefault("sort_keys", False)
    opts.setdefault("allow_unicode", True)
    with path.open("w", encoding=encoding) as stream:
        yaml.safe_dump(data, stream, **opts)


def yaml_iter_dumps(data: Iterable[Any], **kwargs: Any) -> Iterator[str]:
    opts = _split_opts(kwargs, _YAML_DUMP_OPTS)
    opts.setdefault("sort_keys", False)
    opts.setdefault("allow_unicode", True)
    opts["explicit_start"] = True
    for doc in data:
        yield yaml.safe_dump(doc, **opts)


def yaml_iter_save(path: Path, data: Iterable[Any], **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    opts = _split_opts(kwargs, _YAML_DUMP_OPTS)
    opts.setdefault("sort_keys", False)
    opts.setdefault("allow_unicode", True)
    with path.open("w", encoding=encoding) as stream:
        yaml.safe_dump_all(data, stream, **opts)


def yaml_append(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    opts = _split_opts(kwargs, _YAML_DUMP_OPTS)
    opts.setdefault("sort_keys", False)
    opts.setdefault("allow_unicode", True)
    opts["explicit_start"] = True
    has_content = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding=encoding) as stream:
        if has_content:
            stream.write("\n")
        yaml.safe_dump(data, stream, **opts)


def yaml_validate(path: Path, **kwargs: Any) -> bool:
    for _ in yaml_iter_load(path, **kwargs):
        pass
    return True


def yaml_validates(data: str | bytes, **kwargs: Any) -> bool:
    for _ in yaml_iter_loads(data, **kwargs):
        pass
    return True


# ---------------------------------------------------------------------------
# TOML
# ---------------------------------------------------------------------------
def toml_loads(data: str | bytes, **kwargs: Any) -> Any:
    import tomlkit

    native = bool(kwargs.pop("native", False))
    encoding = kwargs.pop("encoding", "utf-8")
    text = data.decode(encoding) if isinstance(data, (bytes, bytearray)) else data
    doc = tomlkit.parse(text)
    return doc if native else doc.unwrap()


def toml_load(path: Path, **kwargs: Any) -> Any:
    import tomlkit

    native = bool(kwargs.pop("native", False))
    encoding = kwargs.pop("encoding", "utf-8")
    with path.open("r", encoding=encoding) as stream:
        doc = tomlkit.load(stream)
    return doc if native else doc.unwrap()


def toml_dumps(data: Any, **kwargs: Any) -> str:
    import tomlkit

    sort_keys = bool(kwargs.pop("sort_keys", False))
    if isinstance(data, tomlkit.TOMLDocument):
        return tomlkit.dumps(data, sort_keys=sort_keys)
    return tomlkit.dumps(data, sort_keys=sort_keys)


def toml_save(path: Path, data: Any, **kwargs: Any) -> None:
    import tomlkit

    encoding = kwargs.pop("encoding", "utf-8")
    sort_keys = bool(kwargs.pop("sort_keys", False))
    with path.open("w", encoding=encoding) as stream:
        tomlkit.dump(data, stream, sort_keys=sort_keys)


def toml_validate(path: Path, **kwargs: Any) -> bool:
    toml_load(path, native=True, **kwargs)
    return True


def toml_validates(data: str | bytes, **kwargs: Any) -> bool:
    toml_loads(data, native=True, **kwargs)
    return True


# ---------------------------------------------------------------------------
# XML
# ---------------------------------------------------------------------------
def xml_loads(data: str | bytes, **kwargs: Any) -> Any:
    native = bool(kwargs.pop("native", False))
    encoding = kwargs.pop("encoding", "utf-8")
    text = data.decode(encoding) if isinstance(data, (bytes, bytearray)) else data
    _reject_unsafe_xml(text)
    root = ET.fromstring(text)
    return root if native else _xml_to_data(root)


def xml_load(path: Path, **kwargs: Any) -> Any:
    encoding = kwargs.pop("encoding", "utf-8")
    text = path.read_text(encoding=encoding)
    return xml_loads(text, **kwargs)


def xml_iter_load(path: Path, **kwargs: Any) -> Iterator[Any]:
    tag = kwargs.pop("tag", None)
    native = bool(kwargs.pop("native", False))
    encoding = kwargs.pop("encoding", "utf-8")
    text = path.read_text(encoding=encoding)
    _reject_unsafe_xml(text)

    def _gen() -> Iterator[Any]:
        for _event, elem in ET.iterparse(io.StringIO(text), events=("end",)):
            if tag is None or elem.tag == tag:
                yield elem if native else _xml_to_data(elem)
                elem.clear()

    return _gen()


def xml_iter_loads(data: str | bytes, **kwargs: Any) -> Iterator[Any]:
    tag = kwargs.pop("tag", None)
    native = bool(kwargs.pop("native", False))
    encoding = kwargs.pop("encoding", "utf-8")
    text = data.decode(encoding) if isinstance(data, (bytes, bytearray)) else data
    _reject_unsafe_xml(text)

    def _gen() -> Iterator[Any]:
        for _event, elem in ET.iterparse(io.StringIO(text), events=("end",)):
            if tag is None or elem.tag == tag:
                yield elem if native else _xml_to_data(elem)
                elem.clear()

    return _gen()


def xml_dumps(data: Any, **kwargs: Any) -> str:
    encoding = kwargs.pop("encoding", "unicode")
    xml_declaration = kwargs.pop("xml_declaration", None)
    short_empty_elements = kwargs.pop("short_empty_elements", True)
    method = kwargs.pop("method", "xml")
    if isinstance(data, ET.Element):
        root = data
    elif isinstance(data, ET.ElementTree):
        root = data.getroot()
    elif isinstance(data, dict) and len(data) == 1:
        root_tag, root_value = next(iter(data.items()))
        root = _data_to_xml(root_tag, root_value)
    else:
        root = _data_to_xml("root", data)
    ET.indent(root, space="    ")
    return ET.tostring(
        root,
        encoding=encoding,
        xml_declaration=xml_declaration,
        short_empty_elements=short_empty_elements,
        method=method,
    )


def xml_save(path: Path, data: Any, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    kwargs.setdefault("xml_declaration", True)
    xml_text = xml_dumps(data, encoding="unicode", **kwargs)
    path.write_text(xml_text, encoding=encoding)


def xml_validate(path: Path, **kwargs: Any) -> bool:
    xml_load(path, native=True, **kwargs)
    return True


def xml_validates(data: str | bytes, **kwargs: Any) -> bool:
    xml_loads(data, native=True, **kwargs)
    return True


# ---------------------------------------------------------------------------
# Pickle
# ---------------------------------------------------------------------------
def pickle_loads(data: bytes | bytearray | memoryview, **kwargs: Any) -> Any:
    if isinstance(data, str):
        raise TypeError("Pickle input must be bytes-like, not str.")
    opts = {k: kwargs[k] for k in ("fix_imports", "encoding", "errors", "buffers") if k in kwargs}
    return pickle.loads(data, **opts)


def pickle_load(path: Path, **kwargs: Any) -> Any:
    opts = {k: kwargs[k] for k in ("fix_imports", "encoding", "errors", "buffers") if k in kwargs}
    with path.open("rb") as stream:
        return pickle.load(stream, **opts)


def pickle_dumps(data: Any, **kwargs: Any) -> bytes:
    opts = {k: kwargs[k] for k in ("protocol", "fix_imports", "buffer_callback") if k in kwargs}
    return pickle.dumps(data, **opts)


def pickle_save(path: Path, data: Any, **kwargs: Any) -> None:
    opts = {k: kwargs[k] for k in ("protocol", "fix_imports", "buffer_callback") if k in kwargs}
    with path.open("wb") as stream:
        pickle.dump(data, stream, **opts)


STRUCTURED_HANDLERS = [
    FormatHandler(
        name="json",
        extensions=(".json",),
        binary=False,
        capabilities=frozenset({"load", "save", "loads", "dumps", "iter_dumps", "validate", "validates"}),
        load_fn=json_load,
        save_fn=json_save,
        loads_fn=json_loads,
        dumps_fn=json_dumps,
        iter_dumps_fn=json_iter_dumps,
        validate_fn=json_validate,
        validates_fn=json_validates,
    ),
    FormatHandler(
        name="jsonl",
        extensions=(".jsonl",),
        aliases=("ndjson",),
        binary=False,
        capabilities=frozenset({
            "load", "save", "loads", "dumps", "iter_load", "iter_save",
            "iter_loads", "iter_dumps", "append", "validate", "validates",
        }),
        load_fn=jsonl_load,
        save_fn=jsonl_save,
        loads_fn=jsonl_loads,
        dumps_fn=jsonl_dumps,
        iter_load_fn=jsonl_iter_load,
        iter_save_fn=jsonl_iter_save,
        iter_loads_fn=jsonl_iter_loads,
        iter_dumps_fn=jsonl_iter_dumps,
        append_fn=jsonl_append,
        validate_fn=jsonl_validate,
        validates_fn=jsonl_validates,
    ),
    FormatHandler(
        name="yaml",
        extensions=(".yaml", ".yml"),
        binary=False,
        capabilities=frozenset({
            "load", "save", "loads", "dumps", "iter_load", "iter_save",
            "iter_loads", "iter_dumps", "append", "validate", "validates",
        }),
        load_fn=yaml_load,
        save_fn=yaml_save,
        loads_fn=yaml_loads,
        dumps_fn=yaml_dumps,
        iter_load_fn=yaml_iter_load,
        iter_save_fn=yaml_iter_save,
        iter_loads_fn=yaml_iter_loads,
        iter_dumps_fn=yaml_iter_dumps,
        append_fn=yaml_append,
        validate_fn=yaml_validate,
        validates_fn=yaml_validates,
    ),
    FormatHandler(
        name="toml",
        extensions=(".toml",),
        binary=False,
        capabilities=frozenset({"load", "save", "loads", "dumps", "validate", "validates", "native"}),
        load_fn=toml_load,
        save_fn=toml_save,
        loads_fn=toml_loads,
        dumps_fn=toml_dumps,
        validate_fn=toml_validate,
        validates_fn=toml_validates,
    ),
    FormatHandler(
        name="xml",
        extensions=(".xml",),
        binary=False,
        capabilities=frozenset({"load", "save", "loads", "dumps", "iter_load", "iter_loads", "validate", "validates", "native"}),
        load_fn=xml_load,
        save_fn=xml_save,
        loads_fn=xml_loads,
        dumps_fn=xml_dumps,
        iter_load_fn=xml_iter_load,
        iter_loads_fn=xml_iter_loads,
        validate_fn=xml_validate,
        validates_fn=xml_validates,
    ),
    FormatHandler(
        name="pickle",
        extensions=(".pkl", ".pickle"),
        aliases=("pkl",),
        binary=True,
        capabilities=frozenset({"load", "save", "loads", "dumps"}),
        load_fn=pickle_load,
        save_fn=pickle_save,
        loads_fn=pickle_loads,
        dumps_fn=pickle_dumps,
    ),
]
