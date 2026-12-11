"""Three-level object-detection result containers."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha1
import math
from numbers import Integral
import random
import sys
import uuid
import weakref
from collections.abc import ItemsView, KeysView, ValuesView
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

if TYPE_CHECKING:
    from PIL import Image

import numpy as np
from klygo.utils.progress import _iter_progress

from klygo import files, validators
from .functional import source_size

Names = dict[int, str]
Identity = tuple[str, int]
_RESTORED = object()


def _clone_meta_value(value: Any) -> Any:
    """Fast structural copy for metadata dictionaries."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, dict):
        return {key: _clone_meta_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_meta_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_meta_value(item) for item in value)
    if isinstance(value, set):
        return {_clone_meta_value(item) for item in value}
    copy_method = getattr(value, "copy", None)
    if callable(copy_method) and type(value).__module__.startswith("numpy"):
        return copy_method()
    return deepcopy(value)


def _label(value: Any) -> str:
    result = "" if value is None else str(value).strip()
    if not result:
        raise ValueError("label must be a non-empty string")
    return sys.intern(result)


def _score(value: Any) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise TypeError("score must be a number")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("score must be a finite number between 0 and 1")
    return result


def _coords(value: Iterable[Any]) -> tuple[float, float, float, float]:
    try:
        items = tuple(value)
    except (TypeError, ValueError) as error:
        raise TypeError("box must contain four numeric coordinates") from error
    if any(isinstance(item, (bool, str, bytes)) for item in items):
        raise TypeError("box must contain four numeric coordinates")
    try:
        result = tuple(float(item) for item in items)
    except (TypeError, ValueError) as error:
        raise TypeError("box must contain four numeric coordinates") from error
    if len(result) != 4:
        raise ValueError("box must contain exactly four coordinates")
    if not all(math.isfinite(item) for item in result):
        raise ValueError("box coordinates must be finite")
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError("box must have positive width and height")
    return result


def _size(value: Any) -> tuple[int, int]:
    try:
        width, height = value
    except (TypeError, ValueError) as error:
        raise TypeError("image_size must contain width and height") from error
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, Integral)
        or not isinstance(height, Integral)
    ):
        raise TypeError("image_size values must be integers")
    result = int(width), int(height)
    if min(result) <= 0:
        raise ValueError("image_size values must be positive")
    return result


def _names(value: Optional[Mapping[int, Any] | Sequence[Any]]) -> Names:
    if value is None:
        return {}
    items = value.items() if isinstance(value, Mapping) else enumerate(value)
    result = {}
    for key, value in items:
        if isinstance(key, bool) or not isinstance(key, Integral):
            raise TypeError("class IDs must be non-negative integers")
        if key < 0:
            raise ValueError("class IDs must be non-negative integers")
        result[int(key)] = _label(value)
    return result


def _source(source: Any, source_id: Optional[str]) -> tuple[str, Optional[str]]:
    path = getattr(source, "path", None) or getattr(source, "filename", None)
    source_path = str(path) if path else None
    if source_id is not None:
        result = str(source_id).strip()
        if not result:
            raise ValueError("source_id must be a non-empty string")
        return result, source_path
    if source_path:
        return files.as_posix(files.resolve(source_path)), source_path
    return f"memory:{uuid.uuid4().hex}", None


def _list(value: Any, name: str) -> list[Any]:
    for method in ("detach", "cpu"):
        if hasattr(value, method):
            value = getattr(value, method)()
    if hasattr(value, "tolist"):
        value = value.tolist()
    try:
        return list(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence") from error


class Box:
    """Represent one mutable object annotation with stable frame-local identity."""

    __slots__ = (
        "_owner",
        "_uid",
        "_class_id",
        "_label",
        "_score",
        "_box",
        "_track_id",
        "_metadata",
    )

    def __init__(self, box: Iterable[Any], *, label: str, score: float = 1.0,
                 class_id: Optional[int] = None, uid: Optional[int] = None,
                 track_id: Optional[int | str] = None,
                 metadata: Optional[Mapping[str, Any]] = None) -> None:
        self._owner: Optional[Detection] = None
        self._uid = self._integer(uid, "uid")
        self._class_id = self._integer(class_id, "class_id")
        self._label = _label(label)
        self._score = _score(score)
        self._box = _coords(box)
        self._track_id = self._track(track_id)
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping or None")
        self._metadata: Optional[dict[str, Any]] = (
            deepcopy(dict(metadata)) if metadata else None
        )

    @classmethod
    def _fast_create(
        cls,
        coords: tuple[float, float, float, float],
        label: str,
        score: float,
        class_id: Optional[int],
        uid: Optional[int],
        track_id: Optional[int | str] = None,
        metadata: Optional[dict[str, Any]] = None,
        owner: Optional["Detection"] = None,
    ) -> "Box":
        instance = cls.__new__(cls)
        instance._owner = owner
        instance._uid = uid
        instance._class_id = class_id
        instance._label = label
        instance._score = score
        instance._box = coords
        instance._track_id = track_id
        instance._metadata = metadata
        return instance

    @staticmethod
    def _integer(value: Optional[int], name: str) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer or None")
        value = int(value)
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
        return value

    @staticmethod
    def _track(value: Optional[int | str]) -> Optional[int | str]:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, str))):
            raise TypeError("track_id must be an integer, string, or None")
        return value

    def _notify(self, field: str, before: Any, after: Any) -> None:
        if self._owner is not None and before != after:
            self._owner._box_changed(self, field, before, after)

    def _clone(self) -> "Box":
        class_id = self.class_id if self._class_id is not None else None
        meta = deepcopy(self._metadata) if self._metadata else None
        return Box._fast_create(
            self._box,
            self._label,
            self._score,
            class_id,
            self._uid,
            self._track_id,
            meta,
            None,
        )

    @property
    def uid(self) -> int:
        """Return the stable frame-local UID."""
        if self._uid is None:
            raise RuntimeError("box UID has not been assigned by a Detection")
        return self._uid

    @property
    def label(self) -> str:
        """Return the read-only class label."""
        return self._label

    @property
    def class_id(self) -> int:
        """Return the internal class ID."""
        if self._class_id is None:
            raise RuntimeError("box class ID has not been assigned by a Detection")
        if self._owner is not None:
            return self._owner._resolve_class_id(self._label, self._class_id)
        return self._class_id

    @class_id.setter
    def class_id(self, value: int) -> None:
        value = self._integer(value, "class_id")
        assert value is not None
        if (
            self._owner is not None
            and self._owner._resolve_class_id(self._label, value) != value
        ):
            raise ValueError("class_id must map to the box label in the owning Detection")
        before = self._class_id
        if self._owner is not None and before != value:
            self._owner._before_change()
        self._class_id = value
        self._notify("class_id", before, value)

    @property
    def score(self) -> float:
        """Return the confidence score."""
        return self._score

    @score.setter
    def score(self, value: float) -> None:
        value = _score(value)
        before = self._score
        if self._owner is not None and before != value:
            self._owner._before_change()
        self._score = value
        self._notify("score", before, value)

    @property
    def box(self) -> tuple[float, float, float, float]:
        """Return immutable XYXY coordinates."""
        return self._box

    @box.setter
    def box(self, value: Iterable[Any]) -> None:
        value = _coords(value)
        before = self._box
        if self._owner is not None and before != value:
            self._owner._before_change()
        self._box = value
        self._notify("box", before, value)

    @property
    def track_id(self) -> Optional[int | str]:
        """Return the optional tracking identity."""
        return self._track_id

    @track_id.setter
    def track_id(self, value: Optional[int | str]) -> None:
        value = self._track(value)
        before = self._track_id
        if self._owner is not None and before != value:
            self._owner._before_change()
        self._track_id = value
        self._notify("track_id", before, value)

    @property
    def metadata(self) -> dict[str, Any]:
        """Return box metadata."""
        if self._owner is not None:
            self._owner._before_change()
        if self._metadata is None:
            self._metadata = {}
            if self._owner is not None:
                self._owner._sync_box_metadata_ref(self, self._metadata)
        return self._metadata

    @metadata.setter
    def metadata(self, value: Mapping[str, Any]) -> None:
        if not isinstance(value, Mapping):
            raise TypeError("metadata must be a mapping")
        value = deepcopy(dict(value))
        before = {} if self._metadata is None else self._metadata
        if self._owner is not None and before != value:
            self._owner._before_change()
        self._metadata = value if value else None
        self._notify("metadata", before, value)

    xmin = property(lambda self: self._box[0], doc="Left coordinate.")
    ymin = property(lambda self: self._box[1], doc="Top coordinate.")
    xmax = property(lambda self: self._box[2], doc="Right coordinate.")
    ymax = property(lambda self: self._box[3], doc="Bottom coordinate.")
    width = property(lambda self: self._box[2] - self._box[0], doc="Box width.")
    height = property(lambda self: self._box[3] - self._box[1], doc="Box height.")
    area = property(lambda self: (self._box[2] - self._box[0]) * (self._box[3] - self._box[1]), doc="Box area.")
    aspect_ratio = property(lambda self: (self._box[2] - self._box[0]) / (self._box[3] - self._box[1]), doc="Width divided by height.")
    center_x = property(lambda self: (self._box[0] + self._box[2]) / 2, doc="Horizontal center.")
    center_y = property(lambda self: (self._box[1] + self._box[3]) / 2, doc="Vertical center.")
    center = property(lambda self: (self.center_x, self.center_y), doc="Box center.")
    size = property(lambda self: (self.width, self.height), doc="Box size.")

    def translate(self, dx: float = 0, dy: float = 0) -> None:
        """Move coordinates by a finite offset."""
        if isinstance(dx, (bool, str, bytes)) or isinstance(dy, (bool, str, bytes)):
            raise TypeError("dx and dy must be numbers")
        dx, dy = float(dx), float(dy)
        if not math.isfinite(dx) or not math.isfinite(dy):
            raise ValueError("dx and dy must be finite")
        self.box = self.xmin + dx, self.ymin + dy, self.xmax + dx, self.ymax + dy

    def scale(self, factor: float) -> None:
        """Scale coordinates around the box center."""
        if isinstance(factor, (bool, str, bytes)):
            raise TypeError("factor must be a number")
        factor = float(factor)
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("factor must be a positive finite number")
        half_width, half_height = self.width * factor / 2, self.height * factor / 2
        self.box = (self.center_x - half_width, self.center_y - half_height,
                    self.center_x + half_width, self.center_y + half_height)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the box."""
        return {"uid": self.uid, "class_id": self.class_id, "label": self._label,
                "score": self._score, "box": list(self._box), "track_id": self._track_id,
                "metadata": deepcopy(self._metadata) if self._metadata else {}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Box":
        """Restore a :class:`Box` from a serialized dictionary."""
        validators.validate_type(data, Mapping, "data")
        if "box" not in data:
            raise ValueError("Box dictionary must contain 'box'")
        if "label" not in data:
            raise ValueError("Box dictionary must contain 'label'")
        return cls(
            data["box"],
            label=data["label"],
            score=data.get("score", 1.0),
            class_id=data.get("class_id"),
            uid=data.get("uid"),
            track_id=data.get("track_id"),
            metadata=data.get("metadata"),
        )

    def __iter__(self) -> Iterator[float]:
        """Yield box coordinates (xmin, ymin, xmax, ymax)."""
        yield from self._box

    def __getitem__(self, index: int | slice) -> float | tuple[float, ...]:
        """Index into box coordinates."""
        return self._box[index]

    def __len__(self) -> int:
        """Return coordinate count (4)."""
        return 4

    def __repr__(self) -> str:
        return f"Box(uid={self._uid!r}, label={self._label!r}, score={self._score:.3f})"

