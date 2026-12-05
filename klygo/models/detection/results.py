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


_EMPTY_XYXY = np.empty((0, 4), dtype=np.float64)
_EMPTY_SCORES = np.empty((0,), dtype=np.float64)
_EMPTY_CLASS_IDS = np.empty((0,), dtype=np.int32)
_EMPTY_UIDS = np.empty((0,), dtype=np.int64)


def _precision(value: Any) -> int:
    if isinstance(value, bool) or value not in (16, 32, 64):
        raise ValueError("dtype must be 16, 32, or 64")
    return int(value)


def _cupy() -> Any:
    """Import the optional CUDA array backend only when requested."""
    try:
        import cupy as cp
    except ImportError as error:
        raise ImportError(
            "CUDA detection storage requires CuPy. Install the matching CUDA build, "
            "for example 'pip install \"klygo[gpu-outputs]\"'."
        ) from error
    return cp


def _free_cupy_cache() -> None:
    """Free cached memory in CuPy memory pools if CuPy is loaded."""
    if "cupy" in sys.modules:
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass


def _normalize_device(value: Any) -> str:
    if isinstance(value, bool):
        raise TypeError("CUDA device must be a non-negative integer")
    if isinstance(value, Integral):
        if int(value) < 0:
            raise ValueError("CUDA device must be non-negative")
        return f"cuda:{int(value)}"
    result = str(value).strip().lower()
    if result == "cpu":
        return result
    if result == "cuda":
        return "cuda:0"
    if result.startswith("cuda:"):
        try:
            index = int(result.split(":", 1)[1])
        except ValueError as error:
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'") from error
        if index < 0:
            raise ValueError("CUDA device must be non-negative")
        return f"cuda:{index}"
    raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")


def _array_device(value: Any) -> str:
    if type(value).__module__.split(".", 1)[0] != "cupy":
        return "cpu"
    return f"cuda:{int(value.device.id)}"


def _array_module(device: str) -> Any:
    if device == "cpu":
        return np
    module = _cupy()
    module.cuda.Device(int(device.split(":", 1)[1])).use()
    return module


def _float_dtype(module: Any, bits: int) -> Any:
    return {16: module.float16, 32: module.float32, 64: module.float64}[bits]


def _to_cpu(value: Any) -> np.ndarray:
    return value if isinstance(value, np.ndarray) else _cupy().asnumpy(value)


def _array_copy(value: Any) -> Any:
    """Copy a contiguous NumPy or CuPy array without a CUDA JIT kernel."""
    if isinstance(value, np.ndarray):
        return value.copy()
    module = _cupy()
    if not value.flags.c_contiguous:
        return value.copy()
    result = module.empty_like(value)
    if value.nbytes:
        stream = module.cuda.get_current_stream()
        module.cuda.runtime.memcpyAsync(
            result.data.ptr,
            value.data.ptr,
            value.nbytes,
            module.cuda.runtime.memcpyDeviceToDevice,
            stream.ptr,
        )
    return result


def _array_take_copy(value: Any, indices: Sequence[int]) -> Any:
    """Copy selected rows without compiling a CuPy indexing kernel."""
    if isinstance(value, np.ndarray):
        return value[list(indices)].copy()
    module = _cupy()
    if not value.flags.c_contiguous:
        return value[list(indices)].copy()
    shape = (len(indices),) + value.shape[1:]
    result = module.empty(shape, dtype=value.dtype)
    if not indices or not value.nbytes:
        return result
    row_bytes = value.dtype.itemsize * math.prod(value.shape[1:] or (1,))
    stream = module.cuda.get_current_stream()
    for destination, source in enumerate(indices):
        module.cuda.runtime.memcpyAsync(
            result.data.ptr + destination * row_bytes,
            value.data.ptr + source * row_bytes,
            row_bytes,
            module.cuda.runtime.memcpyDeviceToDevice,
            stream.ptr,
        )
    return result


def _array_concatenate(values: Sequence[Any]) -> Any:
    """Concatenate contiguous arrays without a CuPy join kernel."""
    first = values[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(values, axis=0)
    module = _cupy()
    if any(not value.flags.c_contiguous for value in values):
        return module.concatenate(values, axis=0)
    shape = (sum(len(value) for value in values),) + first.shape[1:]
    result = module.empty(shape, dtype=first.dtype)
    stream = module.cuda.get_current_stream()
    offset = 0
    for value in values:
        if value.nbytes:
            module.cuda.runtime.memcpyAsync(
                result.data.ptr + offset,
                value.data.ptr,
                value.nbytes,
                module.cuda.runtime.memcpyDeviceToDevice,
                stream.ptr,
            )
            offset += value.nbytes
    return result


def _empty_arrays(bits: int, device: str = "cpu") -> tuple[Any, Any, Any, Any]:
    module = _array_module(device)
    float_dtype = _float_dtype(module, bits)
    return (
        module.empty((0, 4), dtype=float_dtype),
        module.empty((0,), dtype=float_dtype),
        module.empty((0,), dtype=module.int32),
        module.empty((0,), dtype=module.int64),
    )


def _signature_precision(signature: tuple[Any, ...], bits: int) -> tuple[Any, ...]:
    """Cast stored baseline float bytes without changing semantic history."""
    if not signature:
        return signature
    target = np.dtype({16: np.float16, 32: np.float32, 64: np.float64}[bits])

    def convert(payload: tuple[str, bytes]) -> tuple[str, bytes]:
        source_dtype, values = payload
        array = np.frombuffer(values, dtype=np.dtype(source_dtype)).astype(target)
        return target.str, array.tobytes()

    return (
        signature[0],
        signature[1],
        signature[2],
        convert(signature[3]),
        convert(signature[4]),
        signature[5],
    )


class Detection:
    """Contain annotations and source identity for one image or video frame."""

    __slots__ = (
        "_source_id",
        "_frame_index",
        "_identity",
        "_device",
        "_precision",
        "_source_path",
        "_image_size",
        "_source",
        "_restore_trace",
        "metadata",
        "_registry",
        "_label_ids",
        "_xyxy",
        "_scores",
        "_class_ids",
        "_uids",
        "_labels",
        "_track_ids",
        "_metas",
        "_boxes_cache",
        "_uid_to_idx",
        "_next_uid",
        "_owner",
        "_fresh_output",
        "__weakref__",
        "__dict__",
    )

    def __init__(self, boxes: Optional[Iterable[Box]] = None, *, source_id: Optional[str] = None,
                 frame_index: int = 0, source_path: Optional[str] = None,
                 image_size: Optional[tuple[int, int]] = None, source: Any = None,
                 metadata: Optional[Mapping[str, Any]] = None,
                 names: Optional[Mapping[int, Any] | Sequence[Any]] = None) -> None:
        if isinstance(frame_index, bool) or not isinstance(frame_index, int):
            raise TypeError("frame_index must be an integer")
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        self._source_id, inferred_path = _source(source, source_id)
        self._frame_index = frame_index
        self._identity = (self._source_id, self._frame_index)
        self._device = "cpu"
        self._precision = 64
        self._source_path = str(source_path) if source_path is not None else inferred_path
        self._image_size = _size(image_size or source_size(source))
        self._source = source
        self._restore_trace = getattr(source, "_preprocessing_trace", None) or None
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping or None")
        self.metadata = _clone_meta_value(dict(metadata)) if metadata else {}
        self._registry = _names(names)
        self._label_ids = {label: class_id for class_id, label in self._registry.items()}
        self._xyxy: np.ndarray = _EMPTY_XYXY
        self._scores: np.ndarray = _EMPTY_SCORES
        self._class_ids: np.ndarray = _EMPTY_CLASS_IDS
        self._uids: np.ndarray = _EMPTY_UIDS
        self._labels: list[str] = []
        self._track_ids: Optional[list[Optional[int | str]]] = None
        self._metas: Optional[list[Optional[dict[str, Any]]]] = None
        self._boxes_cache: Optional[list[Optional[Box]]] = None
        self._uid_to_idx: Optional[dict[int, int]] = None
        self._next_uid = 0
        self._owner: Optional[Detections] = None
        self._fresh_output = False
        if boxes is not None:
            box_list = list(boxes)
            if box_list:
                self._commit(box_list, None)

    @classmethod
    def _from_arrays(
        cls,
        xyxy: Any,
        scores: Any,
        class_ids: Any,
        uids: Any,
        labels: list[str],
        *,
        track_ids: Optional[list[Optional[int | str]]] = None,
        metas: Optional[list[Optional[dict[str, Any]]]] = None,
        next_uid: Optional[int] = None,
        source_id: Optional[str] = None,
        frame_index: int = 0,
        source_path: Optional[str] = None,
        image_size: Optional[tuple[int, int]] = None,
        source: Any = None,
        metadata: Optional[Mapping[str, Any]] = None,
        registry: Optional[Names] = None,
        label_ids: Optional[dict[str, int]] = None,
        precision: Optional[int] = None,
        device: Optional[str] = None,
        restore_trace: Any = None,
    ) -> "Detection":
        instance = cls.__new__(cls)
        if isinstance(frame_index, bool) or not isinstance(frame_index, int):
            raise TypeError("frame_index must be an integer")
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        instance._source_id, inferred_path = _source(source, source_id)
        instance._frame_index = frame_index
        instance._identity = (instance._source_id, instance._frame_index)
        instance._device = _normalize_device(device or _array_device(xyxy))
        if precision is None:
            precision = int(xyxy.dtype.itemsize * 8) if xyxy.size else 64
        instance._precision = _precision(precision)
        instance._source_path = str(source_path) if source_path is not None else inferred_path
        instance._image_size = _size(image_size or source_size(source))
        instance._source = source
        instance._restore_trace = (
            restore_trace
            if restore_trace is _RESTORED or restore_trace is not None
            else (getattr(source, "_preprocessing_trace", None) or None)
        )
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping or None")
        instance.metadata = _clone_meta_value(dict(metadata)) if metadata else {}
        instance._registry = dict(registry) if registry is not None else {}
        instance._label_ids = (
            dict(label_ids)
            if label_ids is not None
            else {lbl: cid for cid, lbl in instance._registry.items()}
        )
        module = _array_module(instance._device)
        float_dtype = _float_dtype(module, instance._precision)
        if class_ids.size and int(class_ids.max()) > np.iinfo(np.int32).max:
            raise OverflowError("class IDs must fit in int32")
        float_limit = np.finfo({16: np.float16, 32: np.float32, 64: np.float64}[instance._precision]).max
        if xyxy.size and bool(module.any(module.abs(xyxy) > float_limit)):
            raise OverflowError(f"box coordinates must fit in float{instance._precision}")
        instance._xyxy = module.asarray(xyxy, dtype=float_dtype)
        instance._scores = module.asarray(scores, dtype=float_dtype)
        instance._class_ids = module.asarray(class_ids, dtype=module.int32)
        instance._uids = module.asarray(uids, dtype=module.int64)
        instance._labels = labels
        instance._track_ids = track_ids
        instance._metas = metas
        instance._boxes_cache = None
        instance._uid_to_idx = None
        if next_uid is not None:
            instance._next_uid = next_uid
        elif len(uids) > 0:
            instance._next_uid = int(uids.max()) + 1
        else:
            instance._next_uid = 0
        instance._owner = None
        instance._fresh_output = False
        return instance

    identity = property(lambda self: self._identity, doc="Stable frame identity.")
    source_id = property(lambda self: self._source_id, doc="Stable source identity.")
    frame_index = property(lambda self: self._frame_index, doc="Frame number in the source.")
    source_path = property(lambda self: self._source_path, doc="Optional physical source path.")
    image_size = property(lambda self: self._image_size, doc="Original width and height.")
    device = property(lambda self: self._device, doc="Read-only annotation array device.")
    dtype = property(lambda self: self._precision, doc="Floating annotation width: 16, 32, or 64 bits.")
    count = property(lambda self: len(self._labels), doc="Current box count.")
    empty = property(lambda self: not self._labels, doc="Whether the frame is empty.")
    has_objects = property(lambda self: bool(self._labels), doc="Whether the frame has boxes.")
    objects = property(lambda self: tuple(self), doc="Box annotations in current order.")
    boxes = property(lambda self: [tuple(row) for row in self._xyxy.tolist()], doc="Coordinates in current order.")
    scores = property(lambda self: self._scores.tolist(), doc="Scores in current order.")
    labels = property(lambda self: list(self._labels), doc="Labels in current order.")

    def to_arrays(self) -> dict[str, Any]:
        """Copy annotation arrays on their current CPU or CUDA device.

        Returns
        -------
        dict
            Independent boxes (N, 4), scores (N,), class_ids (N,), and a Python
            labels list. Arrays retain device and dtype. No pixels are decoded
            and no CUDA annotation arrays are transferred to the CPU.
        """
        return {"boxes": self._xyxy.copy(), "scores": self._scores.copy(),
                "class_ids": self._class_ids.copy(), "labels": list(self._labels)}

    @property
    def class_ids(self) -> list[int]:
        """Class IDs in current order."""
        if not self._labels:
            return []
        if self._owner is not None:
            lookup = self._owner._label_ids
        else:
            lookup = self._label_ids
        return [lookup.get(lbl, cid) for lbl, cid in zip(self._labels, self._class_ids.tolist())]

    uids = property(lambda self: self._uids.tolist(), doc="UIDs in current order.")
    unique_labels = property(lambda self: list(dict.fromkeys(self._labels)), doc="Unique labels.")
    unique_class_ids = property(lambda self: list(dict.fromkeys(self.class_ids)), doc="Unique class IDs.")
    names = property(
        lambda self: (
            dict(self._owner._registry if self._owner is not None else self._registry)
            if "predict_config" in self.metadata
            else dict(zip(self.class_ids, self._labels))
        ),
        doc="Prediction vocabulary snapshot, or active labels for manually built annotations.",
    )

    @property
    def label_counts(self) -> dict[str, int]:
        """Count boxes by label."""
        result: dict[str, int] = {}
        for label in self._labels:
            result[label] = result.get(label, 0) + 1
        return result

    def __len__(self) -> int:
        return len(self._labels)

    def _get_box_at(self, index: int) -> Box:
        if self._boxes_cache is None:
            self._boxes_cache = [None] * len(self._labels)
        box = self._boxes_cache[index]
        if box is None:
            row = self._xyxy[index]
            coords = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            tid = None if self._track_ids is None else self._track_ids[index]
            meta = (
                None
                if self._metas is None or self._metas[index] is None
                else deepcopy(self._metas[index])
            )
            box = Box._fast_create(
                coords=coords,
                label=self._labels[index],
                score=float(self._scores[index]),
                class_id=int(self._class_ids[index]),
                uid=int(self._uids[index]),
                track_id=tid,
                metadata=meta,
                owner=self,
            )
            if meta is not None and self._metas is not None:
                self._metas[index] = meta
            self._boxes_cache[index] = box
        return box

    def _detached_box_at(self, index: int) -> Box:
        if self._boxes_cache is not None and self._boxes_cache[index] is not None:
            return self._boxes_cache[index]._clone()
        row = self._xyxy[index]
        coords = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        tid = None if self._track_ids is None else self._track_ids[index]
        meta = (
            None
            if self._metas is None or self._metas[index] is None
            else deepcopy(self._metas[index])
        )
        cid = int(self._class_ids[index])
        if self._owner is not None:
            cid = self._owner._resolve_class_id(self._labels[index], cid)
        else:
            cid = self._label_ids.get(self._labels[index], cid)
        return Box._fast_create(
            coords=coords,
            label=self._labels[index],
            score=float(self._scores[index]),
            class_id=cid,
            uid=int(self._uids[index]),
            track_id=tid,
            metadata=meta,
            owner=None,
        )

    def __iter__(self) -> Iterator[Box]:
        for index in range(len(self._labels)):
            yield self._get_box_at(index)

    def _subset(self, indices: Iterable[int]) -> "Detection":
        """Return an independent frame containing selected box positions."""
        n = len(self._labels)
        normalized: list[int] = []
        for item in indices:
            if isinstance(item, bool) or not isinstance(item, Integral):
                raise TypeError("box indices must be integers")
            position = int(item)
            position = position + n if position < 0 else position
            if position < 0 or position >= n:
                raise IndexError("box index out of range")
            if position in normalized:
                raise ValueError("box indices must not contain duplicates")
            normalized.append(position)

        track_ids = None if self._track_ids is None else [self._track_ids[i] for i in normalized]
        metas = None if self._metas is None else [deepcopy(self._metas[i]) for i in normalized]
        registry = self._owner._registry if self._owner is not None else self._registry
        label_ids = self._owner._label_ids if self._owner is not None else self._label_ids
        return Detection._from_arrays(
            _array_take_copy(self._xyxy, normalized),
            _array_take_copy(self._scores, normalized),
            _array_take_copy(self._class_ids, normalized),
            _array_take_copy(self._uids, normalized),
            [self._labels[i] for i in normalized],
            track_ids=track_ids,
            metas=metas,
            next_uid=self._next_uid,
            source_id=self.source_id,
            frame_index=self.frame_index,
            source_path=self.source_path,
            image_size=self.image_size,
            source=self._source,
            metadata=self.metadata,
            registry=registry,
            label_ids=label_ids,
            precision=self._precision,
            device=self._device,
            restore_trace=self._restore_trace,
        )

    def __getitem__(self, index: int | slice | Iterable[int]) -> Box | tuple[Box, ...] | "Detection":
        n = len(self._labels)
        if isinstance(index, slice):
            return tuple(self._get_box_at(i) for i in range(*index.indices(n)))
        if isinstance(index, bool):
            raise TypeError("box index must be an integer, slice, or iterable of integers")
        if not isinstance(index, Integral):
            try:
                return self._subset(index)
            except TypeError as error:
                if "box indices" in str(error):
                    raise
                raise TypeError("box index must be an integer, slice, or iterable of integers") from error
        position = int(index)
        if position < 0:
            position += n
        if position < 0 or position >= n:
            raise IndexError("list index out of range")
        return self._get_box_at(position)

    def get_box(self, uid: int) -> Box:
        """Return a box by stable UID."""
        if self._uid_to_idx is None:
            self._uid_to_idx = {u: i for i, u in enumerate(self._uids.tolist())}
        try:
            idx = self._uid_to_idx[uid]
        except KeyError as error:
            raise KeyError(f"box UID {uid} was not found") from error
        return self._get_box_at(idx)

    def _before_change(self) -> None:
        if self._owner is not None:
            self._owner._snapshot_frame_baseline(self)

    def _ensure_private_registry(self) -> None:
        if self._owner is not None and self._registry is self._owner._registry:
            self._registry = dict(self._registry)
            self._label_ids = dict(self._label_ids)

    def _resolve_class_id(self, label: str, fallback: int) -> int:
        if self._owner is not None:
            return self._owner._resolve_class_id(label, fallback)
        return self._label_ids.get(label, fallback)

    def _class(self, label: str, preferred: Optional[int] = None) -> int:
        if self._owner is not None:
            return self._owner._class(label)
        found = self._label_ids.get(label)
        if found is not None:
            return found
        result = preferred if preferred is not None and preferred not in self._registry else max(self._registry, default=-1) + 1
        self._registry[result] = label
        self._label_ids[label] = result
        return result

    def _prepare(self, boxes: Iterable[Box]) -> tuple[list[Box], Names, int]:
        boxes = list(boxes)
        if any(not isinstance(box, Box) for box in boxes):
            raise TypeError("every box must be a Box")
        registry, label_ids = dict(self._registry), dict(self._label_ids)
        prepared, used, next_uid = [], set(), self._next_uid
        seen_objs: set[int] = set()
        for incoming in boxes:
            validators.validate_type(incoming, Box, "box")
            obj_id = id(incoming)
            item = incoming if incoming._owner in (None, self) and obj_id not in seen_objs else incoming._clone()
            seen_objs.add(id(item))
            class_id = label_ids.get(item.label)
            if class_id is None:
                class_id = item._class_id if item._class_id is not None and item._class_id not in registry else max(registry, default=-1) + 1
                registry[class_id] = item.label
                label_ids[item.label] = class_id
            uid = item._uid
            if uid is None or uid in used:
                while next_uid in used:
                    next_uid += 1
                uid, next_uid = next_uid, next_uid + 1
            used.add(uid)
            next_uid = max(next_uid, uid + 1)
            item._uid, item._class_id = uid, class_id
            prepared.append(item)
        return prepared, registry, next_uid

    def _commit(self, boxes: Iterable[Box], operation: Optional[str], *, retain_boxes: bool = True) -> None:
        prepared, registry, next_uid = self._prepare(boxes)
        n = len(prepared)
        if n:
            if max(b._class_id for b in prepared) > np.iinfo(np.int32).max:
                raise OverflowError("class IDs must fit in int32")
            float_limit = np.finfo(
                {16: np.float16, 32: np.float32, 64: np.float64}[self._precision]
            ).max
            if any(abs(value) > float_limit for b in prepared for value in b._box):
                raise OverflowError(f"box coordinates must fit in float{self._precision}")
        self._before_change()
        if self._boxes_cache is not None:
            surviving = {id(b) for b in prepared} if retain_boxes else set()
            for item in self._boxes_cache:
                if item is not None and id(item) not in surviving:
                    item._owner = None

        if n == 0:
            empty_xyxy, empty_scores, empty_class_ids, empty_uids = _empty_arrays(
                self._precision, self._device
            )
            self._xyxy = empty_xyxy
            self._scores = empty_scores
            self._class_ids = empty_class_ids
            self._uids = empty_uids
            self._labels = []
            self._track_ids = None
            self._metas = None
            self._boxes_cache = None
        else:
            module = _array_module(self._device)
            float_dtype = _float_dtype(module, self._precision)
            self._xyxy = module.array([b._box for b in prepared], dtype=float_dtype)
            self._scores = module.array([b._score for b in prepared], dtype=float_dtype)
            self._class_ids = module.array([b._class_id for b in prepared], dtype=module.int32)
            self._uids = module.array([b._uid for b in prepared], dtype=module.int64)
            self._labels = [b._label for b in prepared]
            has_tracks = any(b._track_id is not None for b in prepared)
            self._track_ids = [b._track_id for b in prepared] if has_tracks else None
            has_metas = any(b._metadata for b in prepared)
            self._metas = [b._metadata if b._metadata else None for b in prepared] if has_metas else None
            if retain_boxes:
                self._boxes_cache = list(prepared)
                for item in prepared:
                    item._owner = self
            else:
                self._boxes_cache = None

        self._registry = registry
        self._label_ids = {label: class_id for class_id, label in registry.items()}
        self._next_uid = next_uid
        self._uid_to_idx = None
        if operation and self._owner is not None:
            self._owner._changed(self, operation, {"count": n})

    def _copy_from(self, draft: "Detection", operation: Optional[str]) -> None:
        self._before_change()
        self._device = draft._device
        self._precision = draft._precision
        empty_xyxy, empty_scores, empty_class_ids, empty_uids = _empty_arrays(
            self._precision, self._device
        )
        if self._boxes_cache is not None:
            for item in self._boxes_cache:
                if item is not None:
                    item._owner = None
            self._boxes_cache = None
        self._xyxy = draft._xyxy.copy() if len(draft._labels) else empty_xyxy
        self._scores = draft._scores.copy() if len(draft._labels) else empty_scores
        self._class_ids = draft._class_ids.copy() if len(draft._labels) else empty_class_ids
        self._uids = draft._uids.copy() if len(draft._labels) else empty_uids
        self._labels = list(draft._labels)
        self._track_ids = list(draft._track_ids) if draft._track_ids is not None else None
        self._metas = [deepcopy(m) if m else None for m in draft._metas] if draft._metas is not None else None
        self._registry = dict(draft._registry)
        self._label_ids = dict(draft._label_ids)
        self._next_uid = max(self._next_uid, draft._next_uid)
        self._uid_to_idx = None
        if operation and self._owner is not None:
            self._owner._changed(self, operation, {"count": len(self._labels)})

    def _slice_keep(
        self,
        indices: Sequence[int] | Any,
        operation: Optional[str],
        new_xyxy: Optional[Any] = None,
    ) -> None:
        idx_list = indices.tolist() if hasattr(indices, "tolist") else list(indices)
        unchanged_indices = len(idx_list) == len(self._labels) and all(
            index == position for position, index in enumerate(idx_list)
        )
        module = _array_module(self._device)
        unchanged_boxes = new_xyxy is None or bool(module.array_equal(
            module.asarray(new_xyxy), self._xyxy, equal_nan=True
        ))
        if unchanged_indices and unchanged_boxes:
            return
        self._before_change()
        n = len(idx_list)
        if self._boxes_cache is not None:
            kept_set = set(idx_list)
            for i, b in enumerate(self._boxes_cache):
                if b is not None and i not in kept_set:
                    b._owner = None
            if n == 0:
                self._boxes_cache = None
            else:
                self._boxes_cache = [self._boxes_cache[i] for i in idx_list]
                if new_xyxy is not None:
                    for new_i, b in enumerate(self._boxes_cache):
                        if b is not None:
                            row = new_xyxy[new_i]
                            b._box = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        if n == 0:
            empty_xyxy, empty_scores, empty_class_ids, empty_uids = _empty_arrays(
                self._precision, self._device
            )
            self._xyxy = empty_xyxy
            self._scores = empty_scores
            self._class_ids = empty_class_ids
            self._uids = empty_uids
            self._labels = []
            self._track_ids = None
            self._metas = None
        else:
            self._xyxy = new_xyxy if new_xyxy is not None else self._xyxy[idx_list]
            self._scores = self._scores[idx_list]
            self._class_ids = self._class_ids[idx_list]
            self._uids = self._uids[idx_list]
            self._labels = [self._labels[i] for i in idx_list]
            if self._track_ids is not None:
                self._track_ids = [self._track_ids[i] for i in idx_list]
            if self._metas is not None:
                self._metas = [self._metas[i] for i in idx_list]
        self._uid_to_idx = None
        if operation and self._owner is not None:
            self._owner._changed(self, operation, {"count": n})

    def _find_box_index(self, box: Box) -> Optional[int]:
        uid = box._uid
        if uid is None:
            return None
        if self._uid_to_idx is None:
            self._uid_to_idx = {u: i for i, u in enumerate(self._uids.tolist())}
        idx = self._uid_to_idx.get(uid)
        if idx is not None and self._boxes_cache is not None and idx < len(self._boxes_cache) and self._boxes_cache[idx] is box:
            return idx
        return None

    def _sync_box_metadata_ref(self, box: Box, meta: dict[str, Any]) -> None:
        idx = self._find_box_index(box)
        if idx is not None:
            if self._metas is None:
                self._metas = [None] * len(self._labels)
            self._metas[idx] = meta

    def _box_changed(self, box: Box, field: str, before: Any, after: Any) -> None:
        idx = self._find_box_index(box)
        if idx is not None:
            if field == "box":
                self._xyxy[idx] = after
            elif field == "score":
                self._scores[idx] = after
            elif field == "class_id":
                self._class_ids[idx] = after
            elif field == "track_id":
                if self._track_ids is None:
                    self._track_ids = [None] * len(self._labels)
                self._track_ids[idx] = after
            elif field == "metadata":
                if self._metas is None:
                    self._metas = [None] * len(self._labels)
                self._metas[idx] = box._metadata
        if self._owner is not None:
            self._owner._changed(self, "update_box", {"uid": box.uid, "field": field})

    def _signature(self) -> tuple[Any, ...]:
        n = len(self._labels)
        if n == 0:
            return ()
        cids = tuple(self.class_ids)
        tids = self._track_ids
        metas = self._metas
        cache = self._boxes_cache
        has_extra = (
            (tids is not None and any(t is not None for t in tids))
            or (metas is not None and any(bool(m) for m in metas))
            or (cache is not None and any(b is not None and (b._track_id is not None or bool(b._metadata)) for b in cache))
        )
        if has_extra:
            extra = tuple(
                (
                    (cache[i]._track_id if cache is not None and cache[i] is not None else (None if tids is None else tids[i])),
                    repr(
                        (cache[i]._metadata or {})
                        if cache is not None and cache[i] is not None
                        else ({} if metas is None or metas[i] is None else metas[i])
                    ),
                )
                for i in range(n)
            )
        else:
            extra = ()
        return (
            self._uids.tobytes(),
            tuple(self._labels),
            cids,
            (self._scores.dtype.str, self._scores.tobytes()),
            (self._xyxy.dtype.str, self._xyxy.tobytes()),
            extra,
        )

    def _clone(self, identity: Optional[Identity] = None) -> "Detection":
        source_id, frame_index = identity or self.identity
        registry = self._owner._registry if self._owner is not None else self._registry
        label_ids = self._owner._label_ids if self._owner is not None else self._label_ids
        n = len(self._labels)
        if n == 0:
            empty_xyxy, empty_scores, empty_class_ids, empty_uids = _empty_arrays(
                self._precision, self._device
            )
            return Detection._from_arrays(
                empty_xyxy,
                empty_scores,
                empty_class_ids,
                empty_uids,
                [],
                source_id=source_id,
                frame_index=frame_index,
                source_path=self.source_path,
                image_size=self.image_size,
                source=self._source,
                metadata=self.metadata,
                registry=registry,
                label_ids=label_ids,
                precision=self._precision,
                device=self._device,
                restore_trace=self._restore_trace,
            )
        cids = _array_copy(self._class_ids)
        cache = self._boxes_cache
        tids = None
        if cache is not None and any(b is not None and b._track_id is not None for b in cache):
            tids = [
                (cache[i]._track_id if cache[i] is not None else (None if self._track_ids is None else self._track_ids[i]))
                for i in range(n)
            ]
        elif self._track_ids is not None:
            tids = list(self._track_ids)

        metas = None
        if cache is not None and any(b is not None and b._metadata for b in cache):
            metas = [
                (deepcopy(cache[i]._metadata) if cache[i] is not None and cache[i]._metadata else
                 (deepcopy(self._metas[i]) if self._metas is not None and self._metas[i] else None))
                for i in range(n)
            ]
        elif self._metas is not None:
            metas = [deepcopy(m) if m else None for m in self._metas]

        return Detection._from_arrays(
            _array_copy(self._xyxy),
            _array_copy(self._scores),
            cids,
            _array_copy(self._uids),
            list(self._labels),
            track_ids=tids,
            metas=metas,
            source_id=source_id,
            frame_index=frame_index,
            source_path=self.source_path,
            image_size=self.image_size,
            source=self._source,
            metadata=self.metadata,
            registry=registry,
            label_ids=label_ids,
            precision=self._precision,
            device=self._device,
            restore_trace=self._restore_trace,
        )

    def add_box(self, coordinates: Iterable[Any], *, label: str, score: float = 1.0,
                track_id: Optional[int | str] = None,
                metadata: Optional[Mapping[str, Any]] = None) -> None:
        """Create and append one box."""
        label = _label(label)
        coords = _coords(coordinates)
        score = _score(score)
        track_id = Box._track(track_id)
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping or None")
        meta = deepcopy(dict(metadata)) if metadata else None

        self._before_change()
        self._ensure_private_registry()
        class_id = self._class(label)
        if class_id not in self._registry:
            self._registry[class_id] = label
            self._label_ids[label] = class_id
        uid = self._next_uid
        self._next_uid = uid + 1

        n = len(self._labels)
        module = _array_module(self._device)
        float_dtype = _float_dtype(module, self._precision)
        if class_id > np.iinfo(np.int32).max:
            raise OverflowError("class ID must fit in int32")
        float_limit = np.finfo(
            {16: np.float16, 32: np.float32, 64: np.float64}[self._precision]
        ).max
        if any(abs(value) > float_limit for value in coords):
            raise OverflowError(f"box coordinates must fit in float{self._precision}")
        if n == 0:
            self._xyxy = module.array([coords], dtype=float_dtype)
            self._scores = module.array([score], dtype=float_dtype)
            self._class_ids = module.array([class_id], dtype=module.int32)
            self._uids = module.array([uid], dtype=module.int64)
        else:
            self._xyxy = module.vstack((self._xyxy, module.asarray([coords], dtype=float_dtype)))
            self._scores = module.concatenate((self._scores, module.asarray([score], dtype=float_dtype)))
            self._class_ids = module.concatenate((self._class_ids, module.asarray([class_id], dtype=module.int32)))
            self._uids = module.concatenate((self._uids, module.asarray([uid], dtype=module.int64)))
        self._labels.append(label)
        if track_id is not None or self._track_ids is not None:
            if self._track_ids is None:
                self._track_ids = [None] * n
            self._track_ids.append(track_id)
        if meta is not None or self._metas is not None:
            if self._metas is None:
                self._metas = [None] * n
            self._metas.append(meta)
        if self._boxes_cache is not None:
            self._boxes_cache.append(None)
        if self._uid_to_idx is not None:
            self._uid_to_idx[uid] = n
        if self._owner is not None:
            self._owner._changed(self, "append_box", {"count": n + 1})

    def append(self, box: Box) -> None:
        """Append one box."""
        self._commit([*list(self), box], "append_box")

    def extend(self, boxes: Iterable[Box]) -> None:
        """Append boxes atomically."""
        incoming = list(boxes)
        if any(not isinstance(b, Box) for b in incoming):
            raise TypeError("every box must be a Box")
        self._commit([*list(self), *incoming], "extend_boxes")

    def insert(self, index: int, box: Box) -> None:
        """Insert a box by position."""
        validators.validate_type(box, Box, "box")
        candidates = list(self)
        candidates.insert(index, box)
        self._commit(candidates, "insert_box")

    def replace(self, index: int, box: Box) -> None:
        """Replace a box while preserving its UID."""
        validators.validate_type(box, Box, "box")
        n = len(self._labels)
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError("list index out of range")
        self._before_change()
        self._ensure_private_registry()
        label = box._label
        class_id = self._label_ids.get(label)
        if class_id is None:
            preferred = box._class_id
            class_id = (
                preferred
                if preferred is not None and preferred not in self._registry
                else max(self._registry, default=-1) + 1
            )
            self._registry[class_id] = label
            self._label_ids[label] = class_id
        self._xyxy[index] = box._box
        self._scores[index] = box._score
        self._class_ids[index] = class_id
        self._labels[index] = label
        if box._track_id is not None or self._track_ids is not None:
            if self._track_ids is None:
                self._track_ids = [None] * n
            self._track_ids[index] = box._track_id
        if box._metadata or self._metas is not None:
            if self._metas is None:
                self._metas = [None] * n
            self._metas[index] = deepcopy(box._metadata) if box._metadata else None
        if self._boxes_cache is not None:
            old_box = self._boxes_cache[index]
            if old_box is not None:
                old_box._owner = None
            self._boxes_cache[index] = None
        if self._owner is not None:
            self._owner._changed(self, "replace_box", {"count": n})

    def pop(self, index: int = -1) -> Box:
        """Remove and return a box by position."""
        n = len(self._labels)
        if index < 0:
            index += n
        if index < 0 or index >= n:
            raise IndexError("pop index out of range")
        item = self._get_box_at(index)
        keep = [i for i in range(n) if i != index]
        self._slice_keep(keep, "pop_box")
        item._owner = None
        return item

    def remove_box(self, uid: int) -> None:
        """Remove a box by stable UID."""
        if self._uid_to_idx is None:
            self._uid_to_idx = {u: i for i, u in enumerate(self._uids.tolist())}
        try:
            target_idx = self._uid_to_idx[uid]
        except KeyError as error:
            raise KeyError(f"box UID {uid} was not found") from error
        keep = [i for i in range(len(self._labels)) if i != target_idx]
        self._slice_keep(keep, "remove_box")

    def clear(self) -> "Detection":
        """Remove every box."""
        self._slice_keep([], "clear_boxes")
        return self

    def where(self, predicate: Callable[[Box], bool]) -> "Detection":
        """Remove boxes rejected by a predicate."""
        if not callable(predicate):
            raise TypeError("predicate must be callable")
        kept_indices = []
        for i in range(len(self._labels)):
            if bool(predicate(self._detached_box_at(i))):
                kept_indices.append(i)
        self._slice_keep(kept_indices, "filter_boxes")
        return self

    def map(self, function: Callable[[Box], Optional[Box]]) -> None:
        """Transform boxes atomically using detached drafts."""
        if not callable(function):
            raise TypeError("function must be callable")
        transformed = []
        uids = self._uids.tolist()
        for i in range(len(self._labels)):
            draft = self._detached_box_at(i)
            result = function(draft)
            result = draft if result is None else result
            validators.validate_type(result, Box, "mapped box")
            result._uid = uids[i]
            transformed.append(result)
        self._commit(transformed, "map_boxes")

    def drop(self, labels: Iterable[str]) -> "Detection":
        """Remove boxes with matching labels."""
        if isinstance(labels, str):
            labels = (labels,)
        blocked = {_label(label) for label in labels}
        keep = [i for i, lbl in enumerate(self._labels) if lbl not in blocked]
        self._slice_keep(keep, "drop_labels")
        return self

    def keep(self, labels: Iterable[str]) -> "Detection":
        """Keep only boxes with matching labels."""
        if isinstance(labels, str):
            labels = (labels,)
        allowed = {_label(label) for label in labels}
        keep_indices = [i for i, lbl in enumerate(self._labels) if lbl in allowed]
        self._slice_keep(keep_indices, "keep_labels")
        return self

    def relabel(self, mapping: Mapping[str, str]) -> "Detection":
        """Rename or merge labels."""
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a mapping")
        mapping = {_label(a): _label(b) for a, b in mapping.items()}
        self._before_change()
        new_labels = [mapping.get(lbl, lbl) for lbl in self._labels]
        registry: Names = {}
        label_ids: dict[str, int] = {}
        new_cids: list[int] = []
        for lbl in new_labels:
            cid = label_ids.get(lbl)
            if cid is None:
                cid = len(registry)
                registry[cid] = lbl
                label_ids[lbl] = cid
            new_cids.append(cid)
        if self._boxes_cache is not None:
            for b in self._boxes_cache:
                if b is not None:
                    b._owner = None
            self._boxes_cache = None
        self._labels = new_labels
        module = _array_module(self._device)
        self._class_ids = (
            module.asarray(new_cids, dtype=module.int32)
            if new_cids
            else _empty_arrays(self._precision, self._device)[2]
        )
        self._registry = registry
        self._label_ids = label_ids
        if self._owner is not None:
            self._owner._changed(self, "relabel", {"count": len(self._labels)})
        return self

    def combine(
        self,
        other: "Detection",
        method: str = "union",
        iou: float = 0.5,
    ) -> "Detection":
        """Combine same-label boxes from the same source frame in place.

        Parameters
        ----------
        other : Detection
            Detection with the same identity and image_size.
        method : str, default='union'
            One of union, intersection, average, weighted, first, second, append.
        iou : float, default=0.5
            Minimum IoU for greedy one-to-one same-label matching. Append does
            not match boxes. At zero, matching still requires positive overlap.

        Returns
        -------
        Detection
            This instance, with unmatched boxes retained from both inputs.

        Raises
        ------
        TypeError
            The input or argument types are unsupported.
        ValueError
            Source identity, image_size, method, or IoU is invalid.

        Notes
        -----
        Matched boxes receive a new UID, the higher score, and combination
        metadata. Their previous metadata and track IDs are not preserved.
        Intersection changes matched geometry; it retains unmatched boxes.
        """
        validators.validate_type(other, Detection, "other")
        method_mode, iou_threshold = _validate_combine_args(method, iou)
        _validate_combine_source(self, other)
        boxes_a = list(self)
        boxes_b = list(other)
        if not boxes_a and not boxes_b:
            return self

        pairs = [] if method_mode == "append" else _match_combine_pairs(boxes_a, boxes_b, iou_threshold)
        used_a: set[int] = set()
        used_b: set[int] = set()
        combined_boxes: list[Box] = []
        next_uid = (max(int(u) for u in self._uids.tolist()) + 1) if len(self._uids) else 0

        for pos_a, pos_b in pairs:
            box_a, box_b = boxes_a[pos_a], boxes_b[pos_b]
            coords = _combine_pair_coords(box_a.box, box_b.box, box_a.score, box_b.score, method_mode)
            if coords is None:
                continue
            used_a.add(pos_a)
            used_b.add(pos_b)
            combined_boxes.append(
                Box(
                    uid=next_uid,
                    label=box_a.label,
                    score=max(box_a.score, box_b.score),
                    box=coords,
                    metadata={"combined": True, "method": method_mode},
                )
            )
            next_uid += 1

        final_boxes = [box for i, box in enumerate(boxes_a) if i not in used_a]
        final_boxes.extend(combined_boxes)
        for j, box in enumerate(boxes_b):
            if j in used_b:
                continue
            final_boxes.append(
                Box(
                    uid=next_uid,
                    label=box.label,
                    score=box.score,
                    box=box.box,
                    track_id=box.track_id,
                    metadata=dict(box.metadata) if box.metadata else None,
                )
            )
            next_uid += 1

        self._commit(final_boxes, "combine")
        return self

    def _validate_precision(self, dtype: int) -> int:
        bits = _precision(dtype)
        limit = np.finfo({16: np.float16, 32: np.float32, 64: np.float64}[bits]).max
        module = _array_module(self._device)
        if self._xyxy.size and bool(module.any(module.abs(self._xyxy) > limit)):
            raise OverflowError(f"box coordinates must fit in float{bits}")
        return bits

    def _converted_arrays(self, device: str, dtype: int) -> tuple[Any, Any, Any, Any]:
        """Build converted arrays without mutating this frame."""
        target = _normalize_device(device)
        bits = self._validate_precision(dtype)
        if target == "cpu":
            arrays = tuple(_to_cpu(value) for value in (
                self._xyxy, self._scores, self._class_ids, self._uids
            ))
            return (
                np.asarray(arrays[0], dtype=_float_dtype(np, bits)),
                np.asarray(arrays[1], dtype=_float_dtype(np, bits)),
                np.asarray(arrays[2], dtype=np.int32),
                np.asarray(arrays[3], dtype=np.int64),
            )
        module = _cupy()
        device_index = int(target.split(":", 1)[1])
        with module.cuda.Device(device_index):
            return (
                module.asarray(self._xyxy, dtype=_float_dtype(module, bits)),
                module.asarray(self._scores, dtype=_float_dtype(module, bits)),
                module.asarray(self._class_ids, dtype=module.int32),
                module.asarray(self._uids, dtype=module.int64),
            )

    def _apply_storage(
        self,
        device: str,
        dtype: int,
        arrays: tuple[Any, Any, Any, Any],
    ) -> None:
        """Commit an already validated storage conversion."""
        if self._boxes_cache is not None:
            for box in self._boxes_cache:
                if box is not None:
                    box._owner = None
        self._boxes_cache = None
        self._uid_to_idx = None
        self._xyxy, self._scores, self._class_ids, self._uids = arrays
        self._device = _normalize_device(device)
        self._precision = _precision(dtype)

    def _convert_storage(self, device: str, dtype: int) -> None:
        """Convert one frame under collection-level storage control."""
        target, bits = _normalize_device(device), self._validate_precision(dtype)
        if target == self._device and bits == self._precision:
            return
        arrays = self._converted_arrays(target, bits)
        self._apply_storage(target, bits, arrays)

    def _resolve_source(self) -> Any:
        if self._source is not None: return self._source
        if self.source_path is None: raise RuntimeError("Cannot access frame pixels: source image is unavailable")
        from klygo import media
        loaded = media.load(self.source_path, verbose=False)
        for item in loaded:
            if len(loaded) == 1 or getattr(item, "frame_index", None) == self.frame_index:
                self._source = item; return item
        raise RuntimeError("Cannot access frame pixels: source frame is unavailable")

    @property
    def image(self) -> "Image.Image":
        """Return an independent PIL copy of this frame's source image.

        Returns
        -------
        PIL.Image.Image
            Unannotated source pixels, resolved lazily from source_path when
            no in-memory source is available. Video sources use frame_index.

        Raises
        ------
        RuntimeError
            No source pixels or source path are available for this frame.
        FileNotFoundError
            The source path no longer exists.
        """
        from klygo import media
        if self._source is not None:
            return media.to_pil(self._source).copy()
        if self.source_path is None:
            raise RuntimeError("Cannot access frame pixels: source image is unavailable")
        with media.load(self.source_path, indexed=True, verbose=False) as frames:
            position = self.frame_index if frames.source_type == "video" else 0
            if position >= len(frames):
                raise RuntimeError("Cannot access frame pixels: source frame is unavailable")
            return media.to_pil(frames[position]).copy()

    def _render(self, mode: str = "default", *, show_labels: bool = True,
                show_scores: bool = True, line_width: Optional[int] = None,
                font_size: Optional[int] = None) -> Any:
        if mode not in {"default", "index", "uid"}:
            raise ValueError("mode must be 'default', 'index', or 'uid'")
        validators.validate_type(show_labels, bool, "show_labels")
        from klygo import graphics
        labels = (
            self.labels
            if mode == "default"
            else ([f"{i} {label}" for i, label in enumerate(self._labels)]
                  if mode == "index"
                  else [f"{uid} {label}" for uid, label in zip(self._uids.tolist(), self._labels)])
        )
        return graphics.draw(
            self._resolve_source(), self.boxes, labels=labels, scores=self.scores,
            line_width=line_width, font_size=font_size,
            show_labels=show_labels, show_scores=show_scores,
        )

    def save(self, output_path: Any, mode: str = "default", *, show_labels: bool = True,
             show_scores: bool = True, line_width: Optional[int] = None,
             font_size: Optional[int] = None, overwrite: bool = False,
             verbose: bool = False) -> None:
        """Draw this frame's boxes and save the annotated image."""
        from klygo import media
        annotated = self._render(
            mode, show_labels=show_labels, show_scores=show_scores,
            line_width=line_width, font_size=font_size,
        )
        media.save(output_path, annotated, overwrite=overwrite, verbose=verbose)

    def preview_box(self, box: Box | Iterable[Any], *, label: Optional[str] = None,
                    score: float = 1.0, show_existing: bool = True,
                    show_labels: bool = True, show_scores: bool = True,
                    preview_color: tuple[int, int, int] = (255, 0, 0),
                    line_width: Optional[int] = None,
                    font_size: Optional[int] = None,
                    width: Optional[int] = None, height: Optional[int] = None,
                    title: str = "Box preview", backend: str = "auto") -> None:
        """Display a non-mutating preview of a proposed box."""
        validators.validate_type(show_labels, bool, "show_labels")
        if isinstance(box, Box):
            candidate = box
        else:
            if label is None:
                raise ValueError("label is required when previewing coordinates")
            candidate = Box(box, label=label, score=score)
        if (not isinstance(preview_color, tuple) or len(preview_color) != 3
                or any(isinstance(value, bool) or not isinstance(value, int)
                       or not 0 <= value <= 255 for value in preview_color)):
            raise ValueError("preview_color must be an RGB tuple with values from 0 to 255")

        from klygo import graphics
        source = self._resolve_source()
        annotated = source
        if show_existing and self:
            annotated = graphics.draw(
                source, self.boxes, labels=self.labels, scores=self.scores,
                line_width=line_width, font_size=font_size,
                show_labels=show_labels, show_scores=show_scores,
            )
        annotated = graphics.draw(
            annotated, [candidate.box], labels=[f"[preview] {candidate.label}"],
            scores=[candidate.score], line_width=line_width, font_size=font_size,
            box_color=preview_color, show_labels=show_labels, show_scores=show_scores,
        )
        graphics.show(annotated, title=title, width=width, height=height, backend=backend)

    def to_dict(self) -> dict[str, Any]:
        """Serialize annotations without decoding pixels."""
        n = len(self._labels)
        if n == 0:
            boxes_dicts = []
        else:
            cids = self.class_ids
            uids = self._uids.tolist()
            scores = self._scores.tolist()
            coords_list = self._xyxy.tolist()
            tids = self._track_ids
            metas = self._metas
            cache = self._boxes_cache
            boxes_dicts = []
            for i in range(n):
                b_obj = None if cache is None else cache[i]
                meta = (
                    deepcopy(b_obj._metadata)
                    if b_obj is not None and b_obj._metadata
                    else (deepcopy(metas[i]) if metas is not None and metas[i] else {})
                )
                tid = b_obj._track_id if b_obj is not None else (None if tids is None else tids[i])
                boxes_dicts.append({
                    "uid": uids[i],
                    "class_id": cids[i],
                    "label": self._labels[i],
                    "score": scores[i],
                    "box": coords_list[i],
                    "track_id": tid,
                    "metadata": meta,
                })
        return {"source_id": self.source_id, "frame_index": self.frame_index,
                "source_path": self.source_path, "image_size": list(self.image_size),
                "metadata": deepcopy(self.metadata), "names": self.names,
                "boxes": boxes_dicts}

    def _mark_restored(self) -> None:
        """Mark coordinates as restored without applying the trace again."""
        self._restore_trace = _RESTORED

    def restore(self, trace: Optional[Iterable[Mapping[str, Any]]] = None) -> None:
        """Restore this frame's box coordinates to the original image space.

        Parameters
        ----------
        trace : iterable of mappings, optional
            Preprocessing geometry history. By default, use the trace carried
            by the source image.
        """
        if self._restore_trace is _RESTORED:
            return
        active = trace if trace is not None else self._restore_trace
        if active is None:
            active = getattr(self._source, "_preprocessing_trace", None)
        if active is None:
            return
        try:
            steps = list(active)
        except TypeError as error:
            raise TypeError("trace must be an iterable of mappings or None") from error
        if not steps:
            return
        if any(not isinstance(step, Mapping) for step in steps):
            raise TypeError("trace entries must be mappings")
        if "before" not in steps[0]:
            raise ValueError("the first trace entry must contain the original image size")

        from klygo import preprocessing

        restored = preprocessing.restore_boxes(self._xyxy, steps)
        image_size = _size(steps[0]["before"])
        module = _array_module(self._device)
        dtype = _float_dtype(module, self._precision)
        xyxy = module.asarray(restored, dtype=dtype).reshape((-1, 4))
        if self._owner is not None:
            self._owner._snapshot_frame_baseline(self)
        self._xyxy = xyxy
        self._image_size = image_size
        self._restore_trace = _RESTORED
        # A lazy source still points at the original file, so discard queued
        # preprocessing as coordinates return to that original pixel space.
        if self._source.__class__.__name__ == "LazyImage" and hasattr(self._source, "path"):
            from klygo import media

            self._source = media.LazyImage(
                self._source.path,
                backend=getattr(self._source, "backend", "pil"),
                frame_index=getattr(self._source, "frame_index", None),
                reader=getattr(self._source, "reader", None),
            )
        if self._boxes_cache is not None:
            for index, box in enumerate(self._boxes_cache):
                if box is not None:
                    row = xyxy[index]
                    box._box = tuple(float(value) for value in row)
        if self._owner is not None:
            self._owner._changed(self, "restore", {"box_count": len(self), "image_size": image_size})

    def transform(self, *operations: Any) -> "Detection":
        """Apply one or more postprocessing operations or a callable pipeline in-place.

        Parameters
        ----------
        *operations : callable or iterable of callables
            One or more callables, an iterable of callables, or a postprocessing Pipeline.

        Returns
        -------
        Detection
            Self with in-place changes applied.
        """
        if not operations:
            raise ValueError("At least one operation or pipeline must be provided")
        if len(operations) == 1:
            op = operations[0]
            if callable(op):
                op(self)
                return self
            if isinstance(op, Iterable):
                from klygo.postprocessing import compose
                compose(*op)(self)
                return self
            raise TypeError("Operation must be callable")
        from klygo.postprocessing import compose
        compose(*operations)(self)
        return self


class _PackedIdentities(Sequence[Identity]):
    """Create frame identity tuples on demand from compact columns."""

    def __init__(self, store: "_PackedDetectionStore") -> None:
        self.store = store

    def __len__(self) -> int:
        return len(self.store.frame_indices)

    def __getitem__(self, index: int | slice) -> Identity | list[Identity]:
        if isinstance(index, slice):
            return [self.store.identity(self.store.logical_to_physical(position)) for position in range(*index.indices(len(self)))]
        return self.store.identity(self.store.logical_to_physical(index))

    def __iter__(self) -> Iterator[Identity]:
        for position in range(len(self)):
            yield self.store.identity(self.store.logical_to_physical(position))


class _PackedDetectionStore:
    """Store many frames in shared numeric arrays and create facades lazily."""

    def __init__(self, frames: Sequence[Detection], owner: "Detections") -> None:
        module = _array_module(owner._device)
        lengths = [len(frame) for frame in frames]
        self.offsets = module.asarray(
            np.concatenate(([0], np.cumsum(lengths, dtype=np.int64))),
            dtype=module.int64,
        )
        self.xyxy = (
            _array_concatenate([frame._xyxy for frame in frames if len(frame)])
            if any(lengths)
            else module.empty((0, 4), dtype=_float_dtype(module, owner._precision))
        )
        self.scores = (
            _array_concatenate([frame._scores for frame in frames if len(frame)])
            if any(lengths)
            else module.empty((0,), dtype=_float_dtype(module, owner._precision))
        )
        self.class_ids = (
            _array_concatenate([frame._class_ids for frame in frames if len(frame)])
            if any(lengths)
            else module.empty((0,), dtype=module.int32)
        )
        self.uids = (
            _array_concatenate([frame._uids for frame in frames if len(frame)])
            if any(lengths)
            else module.empty((0,), dtype=module.int64)
        )
        source_ids = [frame.source_id for frame in frames]
        self.common_source_id = source_ids[0] if source_ids and all(value == source_ids[0] for value in source_ids) else None
        self.source_ids = None if self.common_source_id is not None else source_ids
        self.frame_indices = np.asarray([frame.frame_index for frame in frames], dtype=np.int64)
        self.identities = _PackedIdentities(self)
        self.identity_positions: Optional[dict[Identity, int]] = None
        source_paths = [frame.source_path for frame in frames]
        self.source_paths = source_paths if any(value is not None for value in source_paths) else None
        self.image_sizes = np.asarray([
            (-1, -1) if frame.image_size is None else frame.image_size
            for frame in frames
        ], dtype=np.int64)
        sources = [frame._source if frame.source_path is None else None for frame in frames]
        self.sources = sources if any(value is not None for value in sources) else None
        metadata = [deepcopy(frame.metadata) if frame.metadata else None for frame in frames]
        self.metadata = metadata if any(value is not None for value in metadata) else None
        traces = [frame._restore_trace for frame in frames]
        self.restore_traces = traces if any(value is not None for value in traces) else None
        label_names = tuple(dict.fromkeys(label for frame in frames for label in frame._labels))
        label_codes = {label: index for index, label in enumerate(label_names)}
        self.label_names = label_names
        self.label_codes = np.asarray(
            [label_codes[label] for frame in frames for label in frame._labels],
            dtype=np.int32,
        )
        track_ids = [
            None if frame._track_ids is None else tuple(frame._track_ids)
            for frame in frames
        ]
        self.track_ids = track_ids if any(value is not None for value in track_ids) else None
        metas = [
            None if frame._metas is None else deepcopy(frame._metas)
            for frame in frames
        ]
        self.metas = metas if any(value is not None for value in metas) else None
        self.next_uids = np.asarray([frame._next_uid for frame in frames], dtype=np.int64)
        label_positions: dict[str, list[int]] = {}
        for position, frame in enumerate(frames):
            for label in dict.fromkeys(frame._labels):
                label_positions.setdefault(label, []).append(position)
        self.label_positions = {
            label: np.asarray(positions, dtype=np.int64)
            for label, positions in label_positions.items()
        }
        self.label_uses = {
            label: len(positions) for label, positions in self.label_positions.items()
        }
        self.overlay_labels: dict[int, set[str]] = {}
        self.cache: weakref.WeakValueDictionary[int, Detection] = weakref.WeakValueDictionary()
        self.overrides: dict[int, Detection] = {}
        self.permutation: Optional[list[int]] = None

    def __len__(self) -> int:
        return len(self.frame_indices)

    def logical_to_physical(self, position: int) -> int:
        length = len(self)
        idx = position + length if position < 0 else position
        if idx < 0 or idx >= length:
            raise IndexError("list index out of range")
        if self.permutation is not None:
            return self.permutation[idx]
        return idx

    def identity(self, position: int) -> Identity:
        source_id = self.common_source_id if self.source_ids is None else self.source_ids[position]
        return source_id, int(self.frame_indices[position])

    @property
    def total_objects(self) -> int:
        return int(self.offsets[-1]) if len(self.offsets) else 0

    def frame(self, owner: "Detections", index: int) -> Detection:
        length = len(self)
        position = index + length if index < 0 else index
        if position < 0 or position >= length:
            raise IndexError("list index out of range")
        existing = self.overrides.get(position)
        if existing is None:
            existing = self.cache.get(position)
        if existing is not None:
            return existing
        start, stop = int(self.offsets[position]), int(self.offsets[position + 1])
        source_id, frame_index = self.identity(position)
        labels = [self.label_names[int(code)] for code in self.label_codes[start:stop]]
        size_values = self.image_sizes[position]
        image_size = None if int(size_values[0]) < 0 else (int(size_values[0]), int(size_values[1]))
        frame = Detection._from_arrays(
            self.xyxy[start:stop],
            self.scores[start:stop],
            self.class_ids[start:stop],
            self.uids[start:stop],
            labels,
            track_ids=(
                None
                if self.track_ids is None or self.track_ids[position] is None
                else list(self.track_ids[position])
            ),
            metas=None if self.metas is None else deepcopy(self.metas[position]),
            next_uid=int(self.next_uids[position]),
            source_id=source_id,
            frame_index=frame_index,
            source_path=None if self.source_paths is None else self.source_paths[position],
            image_size=image_size,
            source=None if self.sources is None else self.sources[position],
            metadata=None if self.metadata is None else self.metadata[position],
            registry=owner._registry,
            label_ids=owner._label_ids,
            precision=owner._precision,
            device=owner._device,
            restore_trace=None if self.restore_traces is None else self.restore_traces[position],
        )
        frame._owner = owner
        frame.__dict__["_packed_position"] = position
        self.cache[position] = frame
        return frame

    def _ensure_identity_positions(self) -> dict[Identity, int]:
        if self.identity_positions is None:
            self.identity_positions = {
                identity: index for index, identity in enumerate(self.identities)
            }
        return self.identity_positions

    def position(self, identity: Identity) -> int:
        return self._ensure_identity_positions()[identity]

    def pin(self, frame: Detection) -> None:
        """Keep an edited facade as the authoritative overlay for its frame."""
        position = frame.__dict__.get("_packed_position")
        if position is not None and 0 <= position < len(self):
            self.overrides[position] = frame
            self.cache[position] = frame

    def positions_for_label(self, label: str) -> list[int]:
        """Return current frame positions containing one label."""
        base = self.label_positions.get(label, ())
        positions = [
            int(position) for position in base
            if int(position) not in self.overlay_labels
            or label in self.overlay_labels[int(position)]
        ]
        present = set(positions)
        positions.extend(
            position
            for position, labels in self.overlay_labels.items()
            if position not in present and label in labels
        )
        return positions

    def update_labels(self, frame: Detection) -> tuple[set[str], set[str]]:
        """Update compact label overlays for an edited frame."""
        position = frame.__dict__.get("_packed_position")
        if position is None:
            return set(), set(frame._labels)
        start, stop = int(self.offsets[position]), int(self.offsets[position + 1])
        before = self.overlay_labels.get(
            position,
            {self.label_names[int(code)] for code in self.label_codes[start:stop]},
        )
        after = set(frame._labels)
        self.overlay_labels[position] = after
        for label in before - after:
            self.label_uses[label] -= 1
            if self.label_uses[label] == 0:
                del self.label_uses[label]
        for label in after - before:
            self.label_uses[label] = self.label_uses.get(label, 0) + 1
        return before, after

    def convert(self, owner: "Detections", device: str, precision: int) -> None:
        """Convert packed base arrays and edited overlays atomically."""
        target = _normalize_device(device)
        module = _array_module(target)
        def converted(array: Any, dtype: Any) -> Any:
            source = _to_cpu(array) if module is np else array
            return module.asarray(source, dtype=dtype)

        arrays = (
            converted(self.xyxy, _float_dtype(module, precision)),
            converted(self.scores, _float_dtype(module, precision)),
            converted(self.class_ids, module.int32),
            converted(self.uids, module.int64),
            converted(self.offsets, module.int64),
        )
        live_frames = dict(self.cache)
        live_frames.update(self.overrides)
        converted = [
            (frame, frame._converted_arrays(target, precision))
            for frame in dict.fromkeys(live_frames.values())
        ]
        self.xyxy, self.scores, self.class_ids, self.uids, self.offsets = arrays
        for frame, frame_arrays in converted:
            frame._apply_storage(target, precision, frame_arrays)


class _PackedFrames:
    """List-like facade over packed frame storage."""

    def __init__(self, owner: "Detections") -> None:
        self.owner = owner

    def __len__(self) -> int:
        return len(self.owner._packed_store)

    def __iter__(self) -> Iterator[Detection]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int | slice) -> Detection | list[Detection]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        pos = self.owner._packed_store.logical_to_physical(index)
        return self.owner._packed_store.frame(self.owner, pos)

    def insert(self, index: int, frame: Detection) -> None:
        self.owner._materialize_packed()
        self.owner._frames.insert(index, frame)

    def extend(self, frames: Iterable[Detection]) -> None:
        self.owner._materialize_packed()
        self.owner._frames.extend(frames)

    def pop(self, index: int = -1) -> Detection:
        self.owner._materialize_packed()
        return self.owner._frames.pop(index)

    def __setitem__(self, index: int | slice, value: Any) -> None:
        self.owner._materialize_packed()
        self.owner._frames[index] = value

    def index(self, frame: Detection) -> int:
        position = frame.__dict__.get("_packed_position")
        if position is None:
            raise ValueError("frame is not in collection")
        if self.owner._packed_store.permutation is not None:
            try:
                logical_idx = self.owner._packed_store.permutation.index(position)
            except ValueError:
                raise ValueError("frame is not in collection")
            if self[logical_idx] is not frame:
                raise ValueError("frame is not in collection")
            return logical_idx
        if self[position] is not frame:
            raise ValueError("frame is not in collection")
        return position


class _PackedIdentityMap(Mapping[Identity, Detection]):
    """Identity lookup that resolves packed frames only when requested."""

    def __init__(self, owner: "Detections") -> None:
        self.owner = owner

    def __getitem__(self, identity: Identity) -> Detection:
        try:
            position = self.owner._packed_store.position(identity)
        except KeyError as error:
            raise KeyError(identity) from error
        return self.owner._packed_store.frame(self.owner, position)

    def __iter__(self) -> Iterator[Identity]:
        return iter(self.owner._packed_store.identities)

    def __len__(self) -> int:
        return len(self.owner._packed_store)


class Detections:
    """Hold a materialized collection or a bounded-memory frame stream."""

    def __init__(self, frames: Iterable[Detection] = (), *, metadata: Optional[Mapping[str, Any]] = None,
                 names: Optional[Mapping[int, Any] | Sequence[Any]] = None,
                 stream: bool = False, packed: bool = False) -> None:
        if metadata is not None and not isinstance(metadata, Mapping): raise TypeError("metadata must be a mapping or None")
        validators.validate_type(stream, bool, "stream")
        validators.validate_type(packed, bool, "packed")
        if stream and packed:
            raise ValueError("stream and packed storage are mutually exclusive")
        self.metadata = _clone_meta_value(dict(metadata or {})); initial_names = _names(names)
        self._registry = initial_names if not stream or "predict_config" in self.metadata else {}
        self._label_ids = {label: class_id for class_id, label in self._registry.items()}
        self._next_class_id = max(self._registry, default=-1) + 1
        self._frames: list[Detection] = []; self._identity_map: dict[Identity, Detection] = {}
        self._frame_labels: dict[Identity, set[str]] = {}
        self._label_uses: dict[str, int] = {}
        self._label_frames: dict[str, set[Identity]] = {}
        self._edit_depth = 0
        self._edit_dirty: dict[Identity, Detection] = {}
        self._edit_changes = 0
        self._edit_operation = "edit"
        self._history: list[dict[str, Any]] = []; self._sequence = 0
        self._device = "cpu"
        self._precision = 64
        self._stream_mode = stream
        initial_frames = None if stream else list(frames)
        if initial_frames:
            self._device = initial_frames[0].device
            self._precision = initial_frames[0].dtype
        self._stream = iter(frames) if stream else None
        self._stream_active = False
        self._stream_started = False
        self._stream_closed = False
        self._packed_store: Optional[_PackedDetectionStore] = None
        self._preferred_label_ids = {label: class_id for class_id, label in initial_names.items()}
        self._baseline_identities: tuple[Identity, ...] = ()
        self._baseline_set: set[Identity] = set()
        self._baseline_signatures: dict[Identity, tuple[Any, ...]] = {}
        if stream:
            self._total_frames = self.metadata.get("requested_total_frames")
        else:
            self._commit(initial_frames or [], None)
            self._total_frames = len(self)
            self._baseline_identities = tuple(frame.identity for frame in self._frames)
            self._baseline_set = set(self._baseline_identities)
            if packed:
                self._pack_frames()

    def _pack_frames(self) -> None:
        """Replace materialized frame objects with shared packed arrays."""
        if self._stream_mode or self._packed_store is not None:
            return
        frames = list(self._frames)
        store = _PackedDetectionStore(frames, self)
        for position, frame in enumerate(frames):
            frame.__dict__["_packed_position"] = position
            frame._owner = self
            store.cache[position] = frame
        self._packed_store = store
        self._frames = _PackedFrames(self)
        self._identity_map = _PackedIdentityMap(self)
        self._frame_labels = {}
        self._label_uses = store.label_uses
        self._label_frames = {}
        self._baseline_identities = store.identities
        self._baseline_set = set()

    def _materialize_packed(self) -> None:
        """Materialize every packed facade before structural collection edits."""
        if self._packed_store is None:
            return
        store = self._packed_store
        frames = [store.frame(self, store.logical_to_physical(index)) for index in range(len(store))]
        self._packed_store = None
        self._frames = frames
        self._identity_map = {frame.identity: frame for frame in frames}
        for frame in frames:
            frame._owner = self
            frame.__dict__.pop("_packed_position", None)
        self._baseline_identities = tuple(frame.identity for frame in frames)
        self._baseline_set = set(self._baseline_identities)
        self._synchronize_registry()

    def _snapshot_frame_baseline(self, frame: Detection) -> None:
        identity = frame.identity
        is_baseline = identity in self._baseline_set
        if self._packed_store is not None:
            position = frame.__dict__.get("_packed_position")
            is_baseline = position is not None and self._packed_store.identities[position] == identity
        if is_baseline and identity not in self._baseline_signatures:
            self._baseline_signatures[identity] = frame._signature()

    def _record(self, operation: str, **details: Any) -> None:
        self._sequence += 1
        self._history.append({"sequence_number": self._sequence, "operation": operation, **deepcopy(details)})

    def _class(self, label: str) -> int:
        found = self._label_ids.get(label)
        if found is not None:
            return found
        preferred = self._preferred_label_ids.get(label)
        found = preferred if preferred is not None and preferred not in self._registry else self._next_class_id
        while found in self._registry:
            found += 1
        self._next_class_id = max(self._next_class_id, found + 1)
        self._registry[found] = label
        self._label_ids[label] = found
        return found

    def _reconcile(self, incoming: Detection, identity: Optional[Identity] = None) -> Detection:
        validators.validate_type(incoming, Detection, "frame")
        frame = incoming if incoming._owner in (None, self) else incoming._clone()
        if identity is not None and frame.identity != identity:
            frame = frame._clone(identity)
        frame._convert_storage(self._device, self._precision)
        n = len(frame._labels)
        if n > 0:
            cids = frame._class_ids
            changed_cids = False
            new_cids = None
            for i, label in enumerate(frame._labels):
                found = self._label_ids.get(label)
                if found is None:
                    preferred = int(cids[i])
                    if preferred < 0:
                        preferred = self._preferred_label_ids.get(label)
                    if preferred is not None and preferred >= 0 and preferred not in self._registry:
                        found = preferred
                    else:
                        found = self._next_class_id
                        while found in self._registry:
                            found += 1
                    self._registry[found] = label
                    self._label_ids[label] = found
                    self._next_class_id = max(self._next_class_id, found + 1)
                if int(cids[i]) != found:
                    if found > np.iinfo(np.int32).max:
                        raise OverflowError("class IDs must fit in int32")
                    if not changed_cids:
                        new_cids = cids.copy()
                        changed_cids = True
                    new_cids[i] = found
            if changed_cids and new_cids is not None:
                frame._class_ids = new_cids
                if frame._boxes_cache is not None:
                    for i, b in enumerate(frame._boxes_cache):
                        if b is not None:
                            b._class_id = int(new_cids[i])
        frame._registry = self._registry
        frame._label_ids = self._label_ids
        return frame

    def _prepare(self, frames: Iterable[Detection]) -> list[Detection]:
        frames = list(frames)
        if any(not isinstance(frame, Detection) for frame in frames):
            raise TypeError("every frame must be a Detection")
        raw_identities = [frame.identity for frame in frames]
        if len(raw_identities) != len(set(raw_identities)):
            raise ValueError("duplicate frame identity")
        registry, label_ids = dict(self._registry), dict(self._label_ids)
        next_class_id = self._next_class_id
        result, identities = [], set()
        try:
            for incoming in frames:
                frame = self._reconcile(incoming)
                if frame.identity in identities:
                    raise ValueError(f"duplicate frame identity: {frame.identity!r}")
                identities.add(frame.identity)
                result.append(frame)
        except Exception:
            self._registry, self._label_ids = registry, label_ids
            self._next_class_id = next_class_id
            raise
        return result

    def _synchronize_registry(self) -> None:
        """Reconcile active labels after direct mutations on owned frames."""
        ordered: dict[Identity, set[str]] = {}
        uses: dict[str, int] = {}
        label_frames: dict[str, set[Identity]] = {}
        labels: list[str] = []
        seen: set[str] = set()
        for frame in self._frames:
            active: set[str] = set()
            for label in frame._labels:
                active.add(label)
                if label not in seen:
                    seen.add(label)
                    labels.append(label)
            ordered[frame.identity] = active
            for label in active:
                uses[label] = uses.get(label, 0) + 1
                label_frames.setdefault(label, set()).add(frame.identity)
        previous = {label: class_id for class_id, label in self._registry.items()}
        reserved = {previous[label] for label in labels if label in previous}
        registry: Names = ({cid: label for cid, label in self._registry.items() if label in self._preferred_label_ids}
                           if "predict_config" in self.metadata else {})
        used: set[int] = set(registry)

        for label in labels:
            class_id = previous.get(label)
            if label in self._preferred_label_ids and "predict_config" in self.metadata:
                class_id = self._preferred_label_ids[label]
            elif class_id is None or class_id in used:
                while self._next_class_id in used or self._next_class_id in reserved:
                    self._next_class_id += 1
                class_id = self._next_class_id
                self._next_class_id += 1
            registry[class_id] = label
            used.add(class_id)

        self._registry = registry
        self._label_ids = {label: class_id for class_id, label in registry.items()}
        for frame in self._frames:
            frame._registry = self._registry
            frame._label_ids = self._label_ids
        self._frame_labels = ordered
        self._label_uses = uses
        self._label_frames = label_frames

    def _refresh_frame_labels(self, frame: Detection) -> None:
        self._refresh_frames((frame,))

    def _refresh_frames(self, frames: Iterable[Detection]) -> None:
        if self._packed_store is not None:
            changed_labels: set[str] = set()
            for frame in dict.fromkeys(frames):
                before, after = self._packed_store.update_labels(frame)
                changed_labels.update(before ^ after)
            self._label_uses = self._packed_store.label_uses
            for label in changed_labels:
                if self._label_uses.get(label, 0) == 0 and (label not in self._preferred_label_ids or "predict_config" not in self.metadata):
                    class_id = self._label_ids.pop(label, None)
                    if class_id is not None:
                        self._registry.pop(class_id, None)
                elif label not in self._label_ids:
                    self._class(label)
            return
        changes = []
        for frame in dict.fromkeys(frames):
            identity = frame.identity
            before = self._frame_labels.get(identity, set())
            after = set(frame._labels)
            changes.append((identity, before, after))

        for identity, before, after in changes:
            for label in before - after:
                self._label_uses[label] -= 1
                self._label_frames[label].discard(identity)
            for label in after - before:
                self._label_uses[label] = self._label_uses.get(label, 0) + 1
                self._label_frames.setdefault(label, set()).add(identity)
            self._frame_labels[identity] = after

        changed_labels = set().union(
            *(before ^ after for _identity, before, after in changes)
        ) if changes else set()
        for label in changed_labels:
            if self._label_uses.get(label, 0) == 0:
                self._label_uses.pop(label, None)
                self._label_frames.pop(label, None)
                if label not in self._preferred_label_ids or "predict_config" not in self.metadata:
                    class_id = self._label_ids.pop(label)
                    del self._registry[class_id]
            elif label not in self._label_ids:
                self._class(label)

    def _resolve_class_id(self, label: str, fallback: int) -> int:
        return self._label_ids.get(label, fallback)

    def _commit(self, frames: Iterable[Detection], operation: Optional[str]) -> None:
        self._materialize_packed()
        prepared = self._prepare(frames)
        prepared_ids = {id(f) for f in prepared}
        for frame in self._frames:
            if id(frame) not in prepared_ids:
                frame._registry = dict(self._registry)
                frame._label_ids = dict(self._label_ids)
                frame._owner = None
        self._frames = prepared
        self._identity_map = {f.identity: f for f in prepared}
        for frame in prepared:
            frame._owner = self
        self._synchronize_registry()
        self._edit_dirty.clear()
        if operation:
            self._record(operation, count=len(prepared))

    def _insert_frame(self, index: int, frame: Detection, operation: str) -> None:
        validators.validate_type(frame, Detection, "frame")
        if frame.identity in self._identity_map:
            raise ValueError("frame identity already exists")
        frame = self._reconcile(frame)
        self._frames.insert(index, frame)
        self._identity_map[frame.identity] = frame
        frame._owner = self
        self._refresh_frame_labels(frame)
        self._record(operation, count=len(self))

    def _pop_frame(self, index: int, operation: str) -> Detection:
        frame = self._frames.pop(index)
        self._edit_dirty.pop(frame.identity, None)
        registry = dict(self._registry)
        label_ids = dict(self._label_ids)
        del self._identity_map[frame.identity]
        for label in self._frame_labels.pop(frame.identity, set()):
            uses = self._label_uses[label] - 1
            frames = self._label_frames[label]
            frames.discard(frame.identity)
            if uses:
                self._label_uses[label] = uses
            else:
                del self._label_uses[label]
                del self._label_frames[label]
                if label not in self._preferred_label_ids or "predict_config" not in self.metadata:
                    class_id = self._label_ids.pop(label)
                    del self._registry[class_id]
        frame._registry = registry
        frame._label_ids = label_ids
        frame._owner = None
        self._record(operation, count=len(self))
        return frame

    def _changed(self, frame: Detection, operation: str, details: Mapping[str, Any]) -> None:
        if self._packed_store is not None:
            self._packed_store.pin(frame)
        labels_unchanged = operation in ("update_box", "restore")
        if self._edit_depth:
            self._edit_changes += 1
            if not labels_unchanged:
                self._edit_dirty[frame.identity] = frame
            return
        if not labels_unchanged:
            self._refresh_frame_labels(frame)
        self._record(operation, target_identity=frame.identity, changed_fields=dict(details))

    @contextmanager
    def _batch(self, operation: str) -> Iterator["Detections"]:
        outermost = self._edit_depth == 0
        if outermost:
            self._edit_operation = operation
        self._edit_depth += 1
        try:
            yield self
        finally:
            self._edit_depth -= 1
            if outermost:
                dirty = tuple(self._edit_dirty.values())
                changes = self._edit_changes
                self._edit_dirty.clear()
                self._edit_changes = 0
                active = [
                    frame for frame in dirty
                    if (
                        self._packed_store is not None
                        and frame.__dict__.get("_packed_position") is not None
                    ) or self._identity_map.get(frame.identity) is frame
                ]
                self._refresh_frames(active)
                if changes:
                    self._record(self._edit_operation, changed_frames=len(dirty), changes=changes)

    def _require_materialized(self, operation: str) -> None:
        if self._stream_mode:
            raise TypeError(f"{operation} is unavailable for a stream; predict with stream=False")

    def _transform_stream(self, function: Callable[[Detection], Optional[Detection]]) -> None:
        if not self._stream_mode:
            raise TypeError("stream transforms require streaming detections")
        if self._stream_started:
            raise RuntimeError("cannot add a stream transform after consumption has started")
        source = self._stream

        def transformed() -> Iterator[Detection]:
            if source is None:
                return
            for frame in source:
                result = function(frame)
                yield frame if result is None else result

        self._stream = iter(transformed())

    def _iterate_stream(self) -> Iterator[Detection]:
        if self._stream_active:
            raise RuntimeError("detection stream is already being consumed")
        if self._stream_closed or self._stream is None:
            return
        self._stream_active = True
        self._stream_started = True
        try:
            while self._stream is not None:
                try:
                    incoming = next(self._stream)
                except StopIteration:
                    self.close()
                    break
                except Exception:
                    self.close()
                    raise
                try:
                    validators.validate_type(incoming, Detection, "stream frame")
                    frame = self._reconcile(incoming)
                    frame._registry = dict(self._registry)
                    frame._label_ids = dict(self._label_ids)
                    frame._owner = None
                    yield frame
                except Exception:
                    self.close()
                    raise
        finally:
            self._stream_active = False

    @property
    def is_stream(self) -> bool:
        """Whether this collection was created as a one-pass stream."""
        return self._stream_mode

    @property
    def is_packed(self) -> bool:
        """Whether materialized results use compact shared-array storage."""
        return self._packed_store is not None

    @property
    def stream_exhausted(self) -> bool:
        """Whether a streaming collection is closed or fully consumed."""
        return self._stream_mode and self._stream_closed

    def close(self) -> None:
        """Close a streaming collection and its underlying source."""
        if not self._stream_mode or self._stream_closed:
            return
        source, self._stream = self._stream, None
        self._stream_closed = True
        close = getattr(source, "close", None)
        if callable(close):
            close()

    count = property(lambda self: len(self), doc="Current frame count.")
    total_frames = property(lambda self: self._total_frames, doc="Initial frame count.")
    total_objects = property(lambda self: self._total_objects(), doc="Current object count.")
    device = property(lambda self: self._device, doc="Shared annotation array device.")
    dtype = property(lambda self: self._precision, doc="Shared floating annotation width.")
    names = property(
        lambda self: dict(self._registry),
        doc="Active collection class IDs mapped to labels.",
    )
    history = property(lambda self: tuple(deepcopy(self._history)), doc="Read-only history.")
    added_frames = property(lambda self: self._added_frames(), doc="Added identities.")
    deleted_frames = property(lambda self: self._deleted_frames(), doc="Deleted identities.")
    modified_frames = property(lambda self: self._modified_frames(), doc="Modified identities.")

    def _total_objects(self) -> int:
        self._require_materialized("total_objects")
        if self._packed_store is not None:
            base = self._packed_store.total_objects
            for position, frame in self._packed_store.overrides.items():
                start = int(self._packed_store.offsets[position])
                stop = int(self._packed_store.offsets[position + 1])
                base += len(frame) - (stop - start)
            return base
        return sum(len(frame._labels) for frame in self._frames)

    def _added_frames(self) -> tuple[Identity, ...]:
        self._require_materialized("added_frames")
        if self._packed_store is not None:
            return ()
        return tuple(identity for identity in self._identity_map if identity not in self._baseline_set)

    def _deleted_frames(self) -> tuple[Identity, ...]:
        self._require_materialized("deleted_frames")
        if self._packed_store is not None:
            return ()
        return tuple(identity for identity in self._baseline_identities if identity not in self._identity_map)

    def _modified_frames(self) -> tuple[Identity, ...]:
        self._require_materialized("modified_frames")
        if self._packed_store is not None:
            return tuple(
                frame.identity
                for _position, frame in sorted(self._packed_store.overrides.items())
                if frame.identity in self._baseline_signatures
                and frame._signature() != self._baseline_signatures[frame.identity]
            )
        return tuple(
            identity for identity in self._baseline_identities
            if identity in self._baseline_signatures
            and identity in self._identity_map
            and self._identity_map[identity]._signature() != self._baseline_signatures[identity]
        )

    def __len__(self) -> int:
        self._require_materialized("len()")
        return len(self._frames)

    def __iter__(self) -> Iterator[Detection]:
        return self._iterate_stream() if self._stream_mode else iter(self._frames)

    def __getitem__(self, index: int | slice) -> Detection | "Detections":
        self._require_materialized("indexing")
        if isinstance(index, slice):
            return Detections(
                self._frames[index],
                metadata=self.metadata,
                names=self._registry,
                packed=self.is_packed,
            )
        return self._frames[index]

    def copy(self) -> "Detections":
        """Return an independent annotation copy sharing lazy source handles."""
        self._require_materialized("copy()")
        return Detections(
            [frame._clone() for frame in self],
            metadata=self.metadata,
            names=self._registry,
            packed=self.is_packed,
        )

    def pack(self) -> "Detections":
        """Move materialized frames into compact shared-array storage."""
        self._require_materialized("pack()")
        if self._packed_store is None:
            self._pack_frames()
            self._record("pack", count=len(self))
        return self

    def unpack(self) -> "Detections":
        """Materialize every compact frame facade into ordinary storage."""
        self._require_materialized("unpack()")
        if self._packed_store is not None:
            self._materialize_packed()
            self._record("unpack", count=len(self))
        return self

    def shuffle(self, seed: Optional[int] = None) -> None:
        """Shuffle collection frames in place.

        Parameters
        ----------
        seed : int or None, default=None
            Random seed for reproducible permutation. If None, a random
            permutation is applied using a local random generator.

        Returns
        -------
        None
            The collection is shuffled in place.

        Raises
        ------
        TypeError
            If the collection is an unmaterialized stream, or if seed is invalid.
        """
        self._require_materialized("shuffle()")
        if seed is not None:
            validators.validate_type(seed, int, "seed")
        if len(self) <= 1:
            return
        rng = random.Random(seed)
        if self._packed_store is not None:
            if self._packed_store.permutation is None:
                self._packed_store.permutation = list(range(len(self._packed_store)))
            rng.shuffle(self._packed_store.permutation)
            self._baseline_identities = tuple(self._packed_store.identities)
        else:
            rng.shuffle(self._frames)
            self._identity_map = {frame.identity: frame for frame in self._frames}
            self._baseline_identities = tuple(frame.identity for frame in self._frames)
        self._record("shuffle", seed=seed)

    def reverse(self) -> None:
        """Reverse collection frames in place."""
        self._require_materialized("reverse()")
        if len(self) <= 1:
            return
        if self._packed_store is not None:
            if self._packed_store.permutation is None:
                self._packed_store.permutation = list(range(len(self._packed_store)))
            self._packed_store.permutation.reverse()
            self._baseline_identities = tuple(self._packed_store.identities)
        else:
            self._frames.reverse()
            self._identity_map = {frame.identity: frame for frame in self._frames}
            self._baseline_identities = tuple(frame.identity for frame in self._frames)
        self._record("reverse")

    def sort(self, *, key: Optional[Callable[[Detection], Any]] = None, reverse: bool = False) -> None:
        """Sort collection frames in place.

        Parameters
        ----------
        key : callable or None, default=None
            Sort key accepting a ``Detection`` frame. Defaults to
            ``(frame.source_id, frame.frame_index)``.
        reverse : bool, default=False
            Sort in descending order when True.
        """
        self._require_materialized("sort()")
        if key is not None and not callable(key):
            raise TypeError("key must be callable or None")
        validators.validate_type(reverse, bool, "reverse")
        if len(self) <= 1:
            return
        sort_key = key if key is not None else (lambda frame: (frame.source_id, frame.frame_index))
        if self._packed_store is not None:
            perm = self._packed_store.permutation
            if perm is None:
                perm = list(range(len(self._packed_store)))
            decorated = [(sort_key(self[index]), perm[index]) for index in range(len(self))]
            decorated.sort(key=lambda pair: pair[0], reverse=reverse)
            self._packed_store.permutation = [pair[1] for pair in decorated]
            self._baseline_identities = tuple(self._packed_store.identities)
        else:
            self._frames.sort(key=sort_key, reverse=reverse)
            self._identity_map = {frame.identity: frame for frame in self._frames}
            self._baseline_identities = tuple(frame.identity for frame in self._frames)
        self._record("sort", reverse=reverse)

    def get_frame(self, frame_index: int, *, source_id: Optional[str] = None) -> Detection:
        """Return a frame by stable source identity."""
        self._require_materialized("get_frame()")
        if source_id is not None:
            try: return self._identity_map[(str(source_id), frame_index)]
            except KeyError as error: raise KeyError("frame identity was not found") from error
        matches = [f for f in self if f.frame_index == frame_index]
        if not matches: raise KeyError(f"frame index {frame_index} was not found")
        if len(matches) > 1: raise ValueError("frame_index is ambiguous; provide source_id")
        return matches[0]

    def append(self, frame: Detection) -> None:
        """Append a frame."""
        self._require_materialized("append()")
        self._insert_frame(len(self), frame, "append_frame")

    def extend(self, frames: Iterable[Detection]) -> None:
        """Append frames atomically."""
        self._require_materialized("extend()")
        incoming = list(frames)
        if any(not isinstance(f, Detection) for f in incoming): raise TypeError("every frame must be a Detection")
        if {f.identity for f in incoming} & set(self._identity_map): raise ValueError("frame identity already exists")
        identities = [frame.identity for frame in incoming]
        if len(identities) != len(set(identities)):
            raise ValueError("duplicate frame identity")
        registry, label_ids, next_class_id = (
            dict(self._registry),
            dict(self._label_ids),
            self._next_class_id,
        )
        try:
            prepared = [self._reconcile(frame) for frame in incoming]
        except Exception:
            self._registry, self._label_ids = registry, label_ids
            for f in self._frames:
                f._registry = self._registry
                f._label_ids = self._label_ids
            self._next_class_id = next_class_id
            raise
        self._frames.extend(prepared)
        for frame in prepared:
            self._identity_map[frame.identity] = frame
            frame._owner = self
            active = set(frame._labels)
            self._frame_labels[frame.identity] = active
            for label in active:
                self._label_uses[label] = self._label_uses.get(label, 0) + 1
                self._label_frames.setdefault(label, set()).add(frame.identity)
        self._record("extend_frames", count=len(self))

    def insert(self, index: int, frame: Detection) -> None:
        """Insert a frame by position."""
        self._require_materialized("insert()")
        self._insert_frame(index, frame, "insert_frame")

    def replace(self, index: int, frame: Detection) -> None:
        """Replace content while preserving frame identity."""
        self._require_materialized("replace()")
        validators.validate_type(frame, Detection, "frame")
        original = self._frames[index]
        self._snapshot_frame_baseline(original)
        replacement = self._reconcile(frame._clone(original.identity))
        self._edit_dirty.pop(original.identity, None)
        original._registry = dict(self._registry)
        original._label_ids = dict(self._label_ids)
        original._owner = None
        self._frames[index] = replacement
        self._identity_map[original.identity] = replacement
        replacement._owner = self
        self._refresh_frame_labels(replacement)
        self._record("replace_frame", count=len(self))

    def pop(self, index: int = -1) -> Detection:
        """Remove and return a frame by position."""
        self._require_materialized("pop()")
        return self._pop_frame(index, "pop_frame")

    def remove_frame(self, frame_index: int, *, source_id: Optional[str] = None) -> None:
        """Remove a frame by source identity."""
        self._require_materialized("remove_frame()")
        target = self.get_frame(frame_index, source_id=source_id)
        self._pop_frame(self._frames.index(target), "remove_frame")

    def clear(self) -> "Detections":
        """Remove every frame."""
        self._require_materialized("clear()")
        self._commit([], "clear_frames")
        return self

    def merge(self, other: "Detections") -> None:
        """Merge another collection, rejecting any identity collision."""
        self._require_materialized("merge()")
        validators.validate_type(other, Detections, "other")
        other._require_materialized("merge()")
        self.extend(f._clone() for f in other); self._history[-1]["operation"] = "merge"

    def where(self, predicate: Callable[[Detection], bool]) -> "Detections":
        """Remove frames rejected by a predicate."""
        if not callable(predicate): raise TypeError("predicate must be callable")
        if self._stream_mode:
            if self._stream_started:
                raise RuntimeError("cannot add a stream filter after consumption has started")
            source = self._stream

            def filtered() -> Iterator[Detection]:
                if source is None:
                    return
                for original in source:
                    validators.validate_type(original, Detection, "stream frame")
                    if bool(predicate(original._clone())):
                        yield original

            self._stream = iter(filtered())
            self._total_frames = None
            return self
        kept = []
        for frame in self:
            if bool(predicate(frame._clone())):
                kept.append(frame)
        self._commit(kept, "filter_frames")
        return self

    def map(self, function: Callable[[Detection], Optional[Detection]]) -> None:
        """Transform frames atomically using detached drafts."""
        if not callable(function): raise TypeError("function must be callable")
        if self._stream_mode:
            def transform(original: Detection) -> Detection:
                validators.validate_type(original, Detection, "stream frame")
                draft = original._clone()
                result = function(draft)
                result = draft if result is None else result
                validators.validate_type(result, Detection, "mapped frame")
                return draft if result is draft else result._clone(original.identity)
            self._transform_stream(transform)
            return
        transformed = []
        for original in self:
            draft = original._clone()
            result = function(draft)
            result = draft if result is None else result
            validators.validate_type(result, Detection, "mapped frame")
            final_frame = draft if (result is draft and draft.identity == original.identity and draft._owner is None) else result._clone(original.identity)
            transformed.append(final_frame)
        for original in self._frames:
            self._snapshot_frame_baseline(original)
        self._commit(transformed, "map_frames")

    def drop(self, labels: Iterable[str]) -> "Detections":
        """Remove matching boxes from every frame."""
        if isinstance(labels, str):
            labels = (labels,)
        blocked = {_label(label) for label in labels}
        if self._stream_mode:
            def transform(frame: Detection) -> Detection:
                frame.drop(blocked)
                return frame
            self._transform_stream(transform)
            return self
        identities: set[Identity] = set()
        positions: set[int] = set()
        if self._packed_store is not None:
            for label in blocked:
                positions.update(self._packed_store.positions_for_label(label))
        else:
            for label in blocked:
                identities.update(self._label_frames.get(label, ()))
        with self._batch("drop_labels"):
            if self._packed_store is not None:
                for position in positions:
                    self._packed_store.frame(self, position).drop(blocked)
            else:
                for identity in identities:
                    self._identity_map[identity].drop(blocked)
        return self

    def keep(self, labels: Iterable[str]) -> "Detections":
        """Keep only matching boxes in every frame."""
        if isinstance(labels, str):
            labels = (labels,)
        allowed = {_label(label) for label in labels}
        if self._stream_mode:
            def transform(frame: Detection) -> Detection:
                frame.keep(allowed)
                return frame
            self._transform_stream(transform)
            return self
        with self._batch("keep_labels"):
            if self._packed_store is not None:
                for position in range(len(self)):
                    self._packed_store.frame(self, position).keep(allowed)
            else:
                for frame in self._frames:
                    frame.keep(allowed)
        return self

    def relabel(self, mapping: Mapping[str, str]) -> "Detections":
        """Rename or merge labels across all frames."""
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a mapping")
        mapping = {_label(source): _label(target) for source, target in mapping.items()}
        if self._stream_mode:
            def transform(frame: Detection) -> Detection:
                frame.relabel(mapping)
                return frame
            self._transform_stream(transform)
            return self
        identities: set[Identity] = set()
        positions: set[int] = set()
        preferred: dict[str, int] = {}
        for label in mapping:
            if self._packed_store is not None:
                positions.update(self._packed_store.positions_for_label(label))
            else:
                identities.update(self._label_frames.get(label, ()))
            target = mapping[label]
            if target not in self._label_ids and label in self._label_ids:
                preferred.setdefault(target, self._label_ids[label])
        with self._batch("relabel"):
            if self._packed_store is not None:
                for position in positions:
                    self._packed_store.frame(self, position).relabel(mapping)
            else:
                for identity in identities:
                    self._identity_map[identity].relabel(mapping)
        for label, class_id in preferred.items():
            current = self._label_ids.get(label)
            if current is not None and class_id not in self._registry:
                del self._registry[current]
                self._registry[class_id] = label
                self._label_ids[label] = class_id
        return self

    def combine(
        self,
        other: "Detections",
        method: str = "union",
        iou: float = 0.5,
        *,
        verbose: bool = False,
    ) -> "Detections":
        """Combine matching source frames in place and append other-only frames.

        Parameters
        ----------
        other : Detections
            Materialized collection aligned by frame identity, not position.
        method : str, default='union'
            Box combination method forwarded to Detection.combine.
        iou : float, default=0.5
            Minimum IoU for matching same-label boxes.

        verbose : bool, default=False
            Display progress over input frames, including other-only frames.

        Returns
        -------
        Detections
            This instance. Frames unique to either input are retained.

        Raises
        ------
        TypeError
            Inputs are streaming or have unsupported argument types.
        ValueError
            A shared frame has a different image_size, or options are invalid.

        Notes
        -----
        All shared frame sizes are checked before combining any boxes.
        Supports regular and packed collections. The other input is unchanged.
        """
        validators.validate_type(verbose, bool, "verbose")
        validators.validate_type(other, Detections, "other")
        self._require_materialized("combine()")
        other._require_materialized("combine()")
        method_mode, iou_threshold = _validate_combine_args(method, iou)
        other_by_identity = {frame.identity: frame for frame in other}
        # Validate every shared frame before any box or history is changed.
        for frame in self:
            partner = other_by_identity.get(frame.identity)
            if partner is not None:
                _validate_combine_source(frame, partner)
        extra_frames: list[Detection] = []
        with self._batch("combine"):
            if self._packed_store is not None:
                for position in _iter_progress(range(len(self)), verbose, "Combining frames"):
                    frame = self._packed_store.frame(self, position)
                    partner = other_by_identity.pop(frame.identity, None)
                    if partner is not None:
                        frame.combine(partner, method=method_mode, iou=iou_threshold)
            else:
                for frame in _iter_progress(self._frames, verbose, "Combining frames"):
                    partner = other_by_identity.pop(frame.identity, None)
                    if partner is not None:
                        frame.combine(partner, method=method_mode, iou=iou_threshold)
            extra_frames = [frame._clone() for frame in _iter_progress(other, verbose, "Appending other-only frames") if frame.identity in other_by_identity]
        if extra_frames:
            self.extend(extra_frames)
        return self

    def compact(self) -> "Detections":
        """Compact active class IDs to a contiguous zero-based range."""
        self._require_materialized("compact()")
        active = sorted(self.names.items())
        mapping = {old_id: new_id for new_id, (old_id, _label) in enumerate(active)}
        if any(old_id != new_id for old_id, new_id in mapping.items()):
            for frame in self._frames:
                if frame._labels:
                    self._snapshot_frame_baseline(frame)
        registry = {mapping[old_id]: label for old_id, label in active}
        label_ids = {label: class_id for class_id, label in registry.items()}
        self._registry = registry
        self._label_ids = label_ids
        for frame in self._frames:
            frame._registry = self._registry
            frame._label_ids = self._label_ids
        self._next_class_id = len(registry)
        self._record("compact", changed_fields={"class_ids": mapping})
        return self

    def _set_storage(self, device: str, dtype: int, operation: str) -> "Detections":
        """Apply one atomic storage profile to every frame."""
        target, bits = _normalize_device(device), _precision(dtype)
        if target == self._device and bits == self._precision:
            return self
        if target != "cpu":
            module = _cupy()
            device_index = int(target.split(":", 1)[1])
            if device_index >= module.cuda.runtime.getDeviceCount():
                raise ValueError(f"CUDA device {device_index} is unavailable")
        if self._stream_mode:
            def transform(frame: Detection) -> Detection:
                frame._convert_storage(target, bits)
                return frame

            self._transform_stream(transform)
        elif self._packed_store is not None:
            self._packed_store.convert(self, target, bits)
            self._baseline_signatures = {
                identity: _signature_precision(signature, bits)
                for identity, signature in self._baseline_signatures.items()
            }
        else:
            converted = [
                (frame, frame._converted_arrays(target, bits))
                for frame in self._frames
            ]
            baselines = {
                identity: _signature_precision(signature, bits)
                for identity, signature in self._baseline_signatures.items()
            }
            for frame, arrays in converted:
                frame._apply_storage(target, bits, arrays)
            self._baseline_signatures = baselines
        self._device, self._precision = target, bits
        self._record(operation, device=target, dtype=bits)
        return self

    def cuda(self, device: int = 0) -> "Detections":
        """Move every annotation array to one CuPy CUDA device."""
        target = _normalize_device(device)
        return self._set_storage(target, self._precision, "cuda")

    def cpu(self) -> "Detections":
        """Move every annotation array to NumPy CPU storage and free GPU memory pool blocks."""
        result = self._set_storage("cpu", self._precision, "cpu")
        _free_cupy_cache()
        return result

    def astype(self, dtype: int) -> "Detections":
        """Convert every frame's floating annotation arrays to 16, 32, or 64 bits."""
        return self._set_storage(self._device, _precision(dtype), "astype")

    def restore(self, index: Optional[int | Iterable[int]] = None,
                trace: Optional[Iterable[Mapping[str, Any]]] = None) -> None:
        """Restore selected frames' boxes to their original image coordinates.

        Parameters
        ----------
        index : int or iterable of int, optional
            Frame positions to restore. Restore every frame when omitted.
        trace : iterable of mappings, optional
            Geometry history to apply to every selected frame. By default,
            each frame uses the trace carried by its source image.
        """
        shared_trace = trace
        if trace is not None:
            try:
                shared_trace = list(trace)
            except TypeError as error:
                raise TypeError("trace must be an iterable of mappings or None") from error

        if self._stream_mode:
            if index is not None:
                raise TypeError("indexed restore is unavailable for a stream")

            def transform(frame: Detection) -> Detection:
                frame.restore(shared_trace)
                return frame

            self._transform_stream(transform)
            return

        if index is None:
            indices = list(range(len(self._frames)))
        elif isinstance(index, bool):
            raise TypeError("restore indices must be integers")
        elif isinstance(index, Integral):
            indices = [int(index)]
        else:
            try:
                indices = list(index)
            except TypeError as error:
                raise TypeError("index must be an integer, iterable of integers, or None") from error

        normalized: list[int] = []
        for item in indices:
            if isinstance(item, bool) or not isinstance(item, Integral):
                raise TypeError("restore indices must be integers")
            position = int(item)
            position = position + len(self._frames) if position < 0 else position
            if position < 0 or position >= len(self._frames):
                raise IndexError("restore index out of range")
            if position not in normalized:
                normalized.append(position)
        if not normalized:
            return
        with self._batch("restore"):
            for position in normalized:
                self._frames[position].restore(shared_trace)

    def repredict(self, model: Any, index: Optional[int | Iterable[int]] = None, **options: Any) -> None:
        """Replace selected predictions while preserving source identities."""
        self._require_materialized("repredict()")
        if index is None:
            indices = list(range(len(self)))
        elif isinstance(index, bool):
            raise TypeError("prediction indices must be integers")
        elif isinstance(index, int):
            indices = [index]
        else:
            try:
                indices = list(index)
            except TypeError as error:
                raise TypeError("index must be an integer, iterable of integers, or None") from error
        normalized = []
        for item in indices:
            if isinstance(item, bool) or not isinstance(item, int): raise TypeError("prediction indices must be integers")
            item = item + len(self) if item < 0 else item
            if item < 0 or item >= len(self): raise IndexError("prediction index out of range")
            if item not in normalized: normalized.append(item)
        if not normalized:
            return
        predicted = model.predict([self._frames[i]._resolve_source() for i in normalized], stream=False, **options)
        validators.validate_type(predicted, Detections, "model prediction")
        if len(predicted) != len(normalized): raise ValueError("model prediction must return one frame per selected source")
        items = list(self._frames)
        for position, fresh in zip(normalized, predicted):
            original = self._frames[position]
            self._snapshot_frame_baseline(original)
            replacement = fresh._clone(original.identity)
            replacement._source, replacement._source_path, replacement._image_size = original._source, original.source_path, original.image_size
            merged_meta = deepcopy(original.metadata)
            merged_meta.update(fresh.metadata)
            replacement.metadata = merged_meta
            items[position] = replacement
        self._commit(items, "repredict")

    def to_dict(self) -> dict[str, Any]:
        """Serialize annotations without decoding pixels."""
        self._require_materialized("to_dict()")
        return {"count": self.count, "total_frames": self.total_frames,
                "total_objects": self.total_objects, "names": self.names,
                "metadata": deepcopy(self.metadata), "frames": [f.to_dict() for f in self]}

    def save_images(self, output_dir: Any, prefix: str = "frame", mode: str = "default", *,
                    extension: str = ".jpg", show_labels: bool = True,
                    show_scores: bool = True, line_width: Optional[int] = None,
                    font_size: Optional[int] = None, overwrite: bool = False,
                    verbose: bool = False, size: Optional[tuple[int, int]] = None) -> None:
        """Save annotated images, optionally letterboxed to size; return None.

        Size is (width, height). Render before letterboxing so boxes and labels
        scale with the image. Original annotations remain unchanged.
        """
        if mode not in {"default", "index", "uid"}:
            raise ValueError("mode must be 'default', 'index', or 'uid'")
        from klygo import media

        rendered = (
            frame._render(mode, show_labels=show_labels, show_scores=show_scores, line_width=line_width, font_size=font_size)
            for frame in self
        )
        media.save_images(
            output_dir, rendered, prefix=prefix, extension=extension,
            overwrite=overwrite, verbose=verbose, size=size,
        )

    def save_video(self, output_path: Any, fps: float = 30.0, mode: str = "default", *,
                   fourcc: str = "mp4v", show_labels: bool = True,
                   show_scores: bool = True, line_width: Optional[int] = None,
                   font_size: Optional[int] = None, overwrite: bool = False,
                   verbose: bool = False, size: Optional[tuple[int, int]] = None) -> None:
        """Save annotated video, optionally letterboxed to size; return None.

        Size is (width, height). Render before letterboxing so boxes and labels
        scale with the image. Without size, all frame dimensions must match.
        """
        if mode not in {"default", "index", "uid"}:
            raise ValueError("mode must be 'default', 'index', or 'uid'")
        from klygo import media

        rendered = (
            frame._render(mode, show_labels=show_labels, show_scores=show_scores, line_width=line_width, font_size=font_size)
            for frame in self
        )
        media.save_video(
            output_path, rendered, fps=fps, fourcc=fourcc,
            overwrite=overwrite, verbose=verbose, size=size,
        )

    def export(
        self,
        path: str,
        *,
        format: str = "yolo",
        image: bool = True,
        images_dir: str = "images",
        labels_dir: Optional[str] = None,
        yaml_name: Optional[str] = None,
        overwrite: bool = False,
    ) -> None:
        """Export annotations and optional source images."""
        self._require_materialized("export()")
        validators.validate_type(image, bool, "image")
        validators.validate_type(images_dir, str, "images_dir")
        if not images_dir.strip():
            raise ValueError("images_dir must be a non-empty string")
        resolved_labels_dir = ("labels" if image else "pseudo_labels") if labels_dir is None else labels_dir
        resolved_yaml_name = ("data.yaml" if image else "pseudo.yaml") if yaml_name is None else yaml_name
        validators.validate_type(resolved_labels_dir, str, "labels_dir")
        validators.validate_type(resolved_yaml_name, str, "yaml_name")
        if not resolved_labels_dir.strip():
            raise ValueError("labels_dir must be a non-empty string")
        if not resolved_yaml_name.strip():
            raise ValueError("yaml_name must be a non-empty string")
        format = str(format).lower()
        if format == "json":
            files.save(path, self.to_dict(), overwrite=overwrite, verbose=False)
            return
        if format != "yolo": raise ValueError("format must be 'yolo' or 'json'")

        output_dir = files.path(path)
        if files.extension(output_dir).lower() == ".zip":
            if files.exists(output_dir) and not overwrite:
                raise FileExistsError(f"output path already exists: {output_dir}")
            import tempfile
            from klygo import archive

            with tempfile.TemporaryDirectory(prefix="klygo_export_") as temp_dir:
                self.export(
                    temp_dir,
                    format="yolo",
                    image=image,
                    images_dir=images_dir,
                    labels_dir=labels_dir,
                    yaml_name=yaml_name,
                    overwrite=True,
                )
                archive.compress(
                    temp_dir,
                    output_dir,
                    format="zip",
                    overwrite=overwrite,
                    verbose=False,
                    include_root=False,
                )
            return
        labels_root = files.join(output_dir, resolved_labels_dir)
        yaml_path = files.join(output_dir, resolved_yaml_name)
        targets = [labels_root, yaml_path]
        if image:
            images_root = files.join(output_dir, images_dir)
            targets.append(images_root)

        for target in targets:
            if files.exists(target) and not overwrite:
                raise FileExistsError(f"output path already exists: {target}")
        if overwrite:
            for target in targets:
                files.remove(target, missing_ok=True)

        files.mkdir(output_dir)
        files.mkdir(labels_root)
        if image:
            from klygo import media

            files.mkdir(images_root)
        active = sorted(self.names.items())
        names = {index: label for index, (_class_id, label) in enumerate(active)}
        label_ids = {label: key for key, label in names.items()}
        for position, frame in enumerate(self):
            width, height = frame.image_size
            digest = sha1(f"{frame.source_id}:{frame.frame_index}".encode()).hexdigest()[:10]
            stem = f"frame_{position:06d}_{frame.frame_index}_{digest}"
            label_filename = f"{stem}.txt"
            xyxy = frame._xyxy
            lines = [
                f"{label_ids[lbl]} {(row[0]+row[2])/2/width:.6f} {(row[1]+row[3])/2/height:.6f} {(row[2]-row[0])/width:.6f} {(row[3]-row[1])/height:.6f}"
                for lbl, row in zip(frame._labels, xyxy.tolist())
            ]
            if image:
                image_filename = f"{stem}.jpg"
                media.save(
                    files.join(images_root, image_filename),
                    media.to_pil(frame._resolve_source()).convert("RGB"),
                    overwrite=True,
                    verbose=False,
                )
            files.save(
                files.join(labels_root, label_filename),
                lines,
                overwrite=True,
                verbose=False,
            )
        files.save(yaml_path, {"names": names}, overwrite=True, verbose=False)

    def transform(self, *operations: Any) -> "Detections":
        """Apply one or more postprocessing operations or a callable pipeline in-place.

        Parameters
        ----------
        *operations : callable or iterable of callables
            One or more callables, an iterable of callables, or a postprocessing Pipeline.

        Returns
        -------
        Detections
            Self with in-place changes applied.
        """
        if not operations:
            raise ValueError("At least one operation or pipeline must be provided")
        if len(operations) == 1:
            op = operations[0]
            if callable(op):
                op(self)
                return self
            if isinstance(op, Iterable):
                from klygo.postprocessing import compose
                compose(*op)(self)
                return self
            raise TypeError("Operation must be callable")
        from klygo.postprocessing import compose
        compose(*operations)(self)
        return self


_COMBINE_METHODS = ("union", "intersection", "average", "weighted", "first", "second", "append")


def _validate_combine_source(first: Detection, second: Detection) -> None:
    """Require one original-image coordinate system for box combination."""
    if first.identity != second.identity:
        raise ValueError("combined detections must have the same frame identity")
    if first.image_size != second.image_size:
        raise ValueError("combined detections must have the same image_size")


def _validate_combine_args(method: Any, iou: Any) -> tuple[str, float]:
    """Validate and normalize arguments for ``Detection.combine`` and ``Detections.combine``."""
    validators.validate_type(method, str, "method")
    method_mode = method.strip().lower()
    if method_mode not in _COMBINE_METHODS:
        raise ValueError(f"method must be one of {_COMBINE_METHODS}")
    if isinstance(iou, bool) or not isinstance(iou, (int, float)):
        raise TypeError("iou must be a real number")
    iou_threshold = float(iou)
    if not math.isfinite(iou_threshold) or not (0.0 <= iou_threshold <= 1.0):
        raise ValueError("iou must be between 0.0 and 1.0")
    return method_mode, iou_threshold


def _box_area(coords: tuple[float, float, float, float]) -> float:
    return max(0.0, coords[2] - coords[0]) * max(0.0, coords[3] - coords[1])


def _box_intersection(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _match_combine_pairs(
    boxes_a: Sequence[Box],
    boxes_b: Sequence[Box],
    iou_threshold: float,
) -> list[tuple[int, int]]:
    """Compute greedy 1-to-1 same-label box pairs meeting ``iou_threshold``."""
    candidates: list[tuple[float, int, int]] = []
    for pos_a, box_a in enumerate(boxes_a):
        coords_a = box_a.box
        area_a = _box_area(coords_a)
        for pos_b, box_b in enumerate(boxes_b):
            if box_a.label != box_b.label:
                continue
            coords_b = box_b.box
            inter = _box_intersection(coords_a, coords_b)
            union = area_a + _box_area(coords_b) - inter
            score_iou = (inter / union) if union > 0.0 else 0.0
            if (score_iou > 0.0) if iou_threshold == 0.0 else (score_iou >= iou_threshold):
                candidates.append((score_iou, pos_a, pos_b))

    candidates.sort(key=lambda item: item[0], reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, pos_a, pos_b in candidates:
        if pos_a in used_a or pos_b in used_b:
            continue
        used_a.add(pos_a)
        used_b.add(pos_b)
        matched.append((pos_a, pos_b))
    return matched


def _combine_pair_coords(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
    score_a: float,
    score_b: float,
    method: str,
) -> Optional[tuple[float, float, float, float]]:
    """Merge two XYXY boxes into one box according to ``method``."""
    if method == "union":
        return (min(box_a[0], box_b[0]), min(box_a[1], box_b[1]), max(box_a[2], box_b[2]), max(box_a[3], box_b[3]))
    if method == "intersection":
        x1, y1, x2, y2 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1]), min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
        return (x1, y1, x2, y2) if (x2 > x1 and y2 > y1) else None
    if method == "average":
        return tuple((a + b) / 2.0 for a, b in zip(box_a, box_b))  # type: ignore[return-value]
    if method == "weighted":
        total = score_a + score_b
        if total <= 0.0:
            return tuple((a + b) / 2.0 for a, b in zip(box_a, box_b))  # type: ignore[return-value]
        return tuple((score_a * a + score_b * b) / total for a, b in zip(box_a, box_b))  # type: ignore[return-value]
    if method == "first":
        return box_a
    return box_b


def _fast_detection_arrays(
    boxes: Any,
    scores: Any,
    labels: Any,
    class_ids: Any,
    registry: Names,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]]:
    """Return validated arrays when backend output already matches the registry."""
    if not (
        isinstance(boxes, np.ndarray)
        and isinstance(scores, np.ndarray)
        and isinstance(class_ids, np.ndarray)
        and isinstance(labels, (list, tuple))
        and boxes.ndim == 2
        and boxes.shape[1:] == (4,)
        and scores.ndim == 1
        and class_ids.ndim == 1
        and boxes.dtype.kind in "fiu"
        and scores.dtype.kind in "fiu"
        and class_ids.dtype.kind in "iu"
    ):
        return None
    count = boxes.shape[0]
    if len(scores) != count or len(labels) != count or len(class_ids) != count:
        return None
    if count and not all(registry.get(class_id) == label for class_id, label in zip(class_ids.tolist(), labels)):
        return None
    if not np.isfinite(boxes).all():
        raise ValueError("box coordinates must be finite")
    if count and ((boxes[:, 2] <= boxes[:, 0]).any() or (boxes[:, 3] <= boxes[:, 1]).any()):
        raise ValueError("box must have positive width and height")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("score must be a finite number between 0 and 1")
    return (
        boxes.astype(np.float64, copy=True),
        scores.astype(np.float64, copy=True),
        class_ids.astype(np.int32, copy=True),
        np.arange(count, dtype=np.int64),
        list(labels),
    )


def build_detections(images: Sequence[Any], predictions: Sequence[Mapping[str, Any]], *,
                     metadata: Optional[Mapping[str, Any]] = None,
                     names: Optional[Mapping[int, Any] | Sequence[Any]] = None) -> list[Detection]:
    """Build one frame per image from normalized backend predictions.

    Raises
    ------
    ValueError
        If ``images`` and ``predictions`` differ in length, or prediction arrays are mismatched.
    TypeError
        If any prediction entry is not a mapping.
    """
    images, predictions, registry = list(images), list(predictions), _names(names)
    if len(images) != len(predictions): raise ValueError("images and predictions must have the same length")
    registry_rev = {value: key for key, value in registry.items()}
    frames = []
    for position, (image, prediction) in enumerate(zip(images, predictions)):
        if not isinstance(prediction, Mapping): raise TypeError("each prediction must be a mapping")
        raw_coords = prediction.get("boxes", [])
        scoreless = "scores" in prediction and prediction["scores"] is None
        raw_scores = [1.0] * len(raw_coords) if scoreless else prediction.get("scores", [1.0] * len(raw_coords))
        raw_labels = prediction.get(
            "text_labels",
            prediction.get("labels", ["object"] * len(raw_coords)),
        )
        raw_class_ids = prediction.get("class_ids", [None] * len(raw_coords))
        fast = _fast_detection_arrays(
            raw_coords,
            raw_scores,
            raw_labels,
            raw_class_ids,
            registry,
        )
        if fast is not None:
            xyxy_arr, score_arr, cid_arr, uid_arr, label_list = fast
            local = registry
            local_rev = registry_rev
        else:
            coords = _list(raw_coords, "boxes")
            scores = _list(raw_scores, "scores")
            labels = _list(raw_labels, "labels")
            class_ids = _list(raw_class_ids, "class_ids")
            if len({len(coords), len(scores), len(labels), len(class_ids)}) != 1:
                raise ValueError("boxes, scores, labels, and class_ids must have the same length")

            local = dict(registry)
            local_rev = dict(registry_rev)
            n = len(coords)
            if n == 0:
                xyxy_arr = _EMPTY_XYXY
                score_arr = _EMPTY_SCORES
                cid_arr = _EMPTY_CLASS_IDS
                uid_arr = _EMPTY_UIDS
                label_list: list[str] = []
            else:
                xyxy_rows = []
                score_vals = []
                cid_vals = []
                label_list = []
                for coordinates, score, label, preferred in zip(coords, scores, labels, class_ids):
                    lbl = local[label] if not isinstance(label, bool) and isinstance(label, int) and label in local else _label(label)
                    found = local_rev.get(lbl)
                    if found is None:
                        preferred_id = None if preferred is None else Box._integer(preferred, "class_id")
                        found = preferred_id if preferred_id is not None and preferred_id not in local else max(local, default=-1) + 1
                        local[found] = lbl
                        local_rev[lbl] = found
                    xyxy_rows.append(_coords(coordinates))
                    score_vals.append(_score(score))
                    cid_vals.append(found)
                    label_list.append(lbl)
                xyxy_arr = np.array(xyxy_rows, dtype=np.float64)
                score_arr = np.array(score_vals, dtype=np.float64)
                cid_arr = np.array(cid_vals, dtype=np.int32)
                uid_arr = np.arange(n, dtype=np.int64)

        frame_index = getattr(image, "frame_index", None)
        frame_index = position if frame_index is None else frame_index
        source_id, source_path = _source(image, None)
        frame_meta = dict(metadata) if metadata is not None else None
        if scoreless:
            frame_meta = dict(frame_meta or {})
            frame_meta.setdefault("score_kind", "presence_only")
            frame_meta.setdefault("confidence_available", False)
        frame = Detection._from_arrays(
            xyxy_arr,
            score_arr,
            cid_arr,
            uid_arr,
            label_list,
            source_id=source_id,
            frame_index=frame_index,
            source_path=source_path,
            image_size=source_size(image),
            source=image,
            metadata=frame_meta,
            registry=local,
            label_ids=local_rev,
        )
        frame._fresh_output = True
        frames.append(frame)
        if fast is None and len(local) != len(registry):
            registry.update(local)
            registry_rev.update(local_rev)
    return frames


class DetectionGroup:
    """Hold references to same-source materialized Detections collections.

    Parameters
    ----------
    *collections : Detections or mapping of str to Detections
        Distinct same-source collections, or one mapping assigning member names.
        Two positional members are named pred and truth; other counts use set_1,
        set_2, and so on. Names follow input order without inferring label roles.
        Frame order and annotation sets may differ.

    Notes
    -----
    Shared storage and label operations modify the original members and return
    this group for chaining. show() displays an identity-aligned pair and
    returns None without changing annotations or member order.
    Source alignment is rechecked before each operation. Members are processed
    sequentially; a backend failure can leave earlier members already converted.
    Streaming members and duplicate object references are rejected.
    """
    def __init__(self, *collections: Detections | Mapping[str, Detections]):
        if not collections:
            raise ValueError("group requires at least one Detections collection")
        if len(collections) == 1 and isinstance(collections[0], Mapping):
            named = dict(collections[0])
            if not named:
                raise ValueError("group requires at least one Detections collection")
            for name in named:
                validators.validate_type(name, str, "member name")
                if not name.strip():
                    raise ValueError("member names must be non-empty strings")
            collections = tuple(named.values())
        else:
            names = ("pred", "truth") if len(collections) == 2 else tuple(
                f"set_{index + 1}" for index in range(len(collections)))
            named = dict(zip(names, collections))
        for collection in collections:
            validators.validate_type(collection, Detections, "collection")
        if len({id(item) for item in collections}) != len(collections):
            raise ValueError("group members must be distinct collections")
        self._members = tuple(collections)
        self._named = named
        self._validate()

    @property
    def members(self) -> tuple[Detections, ...]:
        """Return the original member collections in insertion order."""
        return self._members

    def __len__(self):
        return len(self._members)

    def __iter__(self):
        return iter(self._members)

    def __getitem__(self, index):
        return self._named[index] if isinstance(index, str) else self._members[index]

    def keys(self) -> KeysView[str]:
        """Return member names in insertion order."""
        return self._named.keys()

    def values(self) -> ValuesView[Detections]:
        """Return the original collections in insertion order."""
        return self._named.values()

    def items(self) -> ItemsView[str, Detections]:
        """Return name/collection pairs in insertion order."""
        return self._named.items()

    def show(
        self,
        index: int = 0,
        *,
        members: tuple[int | str, int | str] | list[int | str] = (0, 1),
        titles: tuple[str, str] | list[str] | None = None,
        show_labels: bool = True,
        show_scores: bool = True,
        backend: str = "auto",
    ) -> None:
        """Display two annotation sets for the same image side by side.

        Parameters
        ----------
        index : int, default=0
            Image position in the first selected member. Negative positions
            follow normal Python indexing.
        members : tuple or list of two int or str, default=(0, 1)
            Distinct members selected by position or name. The second image
            is looked up by identity, so independent shuffling is supported.
        titles : tuple or list of two str, optional
            Panel captions. Defaults to the current selected member names.
        show_labels, show_scores : bool, default=True
            Include class names and confidence scores on bounding boxes.
        backend : str, default='auto'
            Display backend forwarded to graphics.compare().

        Returns
        -------
        None
            Displays one comparison without changing annotations or order.

        Raises
        ------
        TypeError
            The image index or member selectors have unsupported types.
        IndexError
            An image or member position is out of range.
        KeyError
            A selected member name does not exist.
        ValueError
            The selection does not contain two distinct members, group
            sources no longer align, or display options are invalid.
        RuntimeError
            Source pixels are unavailable for a selected image.
        """
        from klygo import graphics

        validators.validate_type(index, int, "index")
        if isinstance(index, bool):
            raise TypeError("index must be an integer, not bool")
        validators.validate_type(members, (tuple, list), "members")
        if len(members) != 2:
            raise ValueError("members must contain exactly two selectors")
        names = tuple(self._named)
        selected_names = []
        selected = []
        for selector in members:
            validators.validate_type(selector, (int, str), "member selector")
            if isinstance(selector, bool):
                raise TypeError("member selectors must be integers or strings, not bool")
            member = self[selector]
            selected.append(member)
            selected_names.append(selector if isinstance(selector, str) else names[selector])
        if selected[0] is selected[1]:
            raise ValueError("members must select two distinct collections")
        self._validate()
        first = selected[0][index]
        second = selected[1].get_frame(first.frame_index, source_id=first.source_id)
        graphics.compare(
            first, second,
            titles=tuple(selected_names) if titles is None else titles,
            show_labels=show_labels,
            show_scores=show_scores,
            backend=backend,
        )

    def rename(self, mapping: Mapping[str, str]) -> "DetectionGroup":
        """Rename members together while preserving their order and references.

        Parameters
        ----------
        mapping : mapping of str to str
            Existing names mapped to non-empty new names. Omitted names remain
            unchanged. Renames are simultaneous, so swapping names is supported.
            An empty mapping leaves names unchanged.

        Returns
        -------
        DetectionGroup
            This group, for chaining. Member annotations and devices are unchanged.

        Raises
        ------
        TypeError
            Mapping is not a mapping or a name is not a string.
        KeyError
            A source name does not exist.
        ValueError
            A new name is empty, final names collide, or sources no longer align.
            Validation finishes before any names are changed.
        """
        validators.validate_type(mapping, Mapping, "mapping")
        self._validate()
        mapping = dict(mapping)
        for old, new in mapping.items():
            validators.validate_type(old, str, "old name")
            validators.validate_type(new, str, "new name")
            if old not in self._named:
                raise KeyError(old)
            if not new.strip():
                raise ValueError("member names must be non-empty strings")
        names = [mapping.get(name, name) for name in self._named]
        if len(set(names)) != len(names):
            raise ValueError("renamed member names must be unique")
        self._named = dict(zip(names, self._members))
        return self

    def _validate(self):
        reference = None
        for collection in self._members:
            if collection.is_stream:
                raise ValueError("group requires materialized Detections collections")
            frames = list(collection)
            sources = {frame.identity: frame.image_size for frame in frames}
            if len(sources) != len(frames):
                raise ValueError("frame identities must be unique")
            if reference is not None and sources != reference:
                raise ValueError("group members must share frame identities and image sizes")
            reference = sources

    def _apply(self, method, *args, **kwargs):
        self._validate()
        for member in self._members:
            getattr(member, method)(*args, **kwargs)
        return self

    def cuda(self, device: int = 0) -> "DetectionGroup":
        """Move all original collections to one CUDA device."""
        return self._apply("cuda", device)

    def cpu(self) -> "DetectionGroup":
        """Move all original collections to CPU storage."""
        return self._apply("cpu")

    def astype(self, dtype: int) -> "DetectionGroup":
        """Convert all members to 16, 32, or 64-bit annotation storage."""
        return self._apply("astype", dtype)

    def drop(self, labels) -> "DetectionGroup":
        """Remove the same labels from every member."""
        labels = labels if isinstance(labels, str) else tuple(labels)
        return self._apply("drop", labels)

    def keep(self, labels) -> "DetectionGroup":
        """Keep the same labels in every member."""
        labels = labels if isinstance(labels, str) else tuple(labels)
        return self._apply("keep", labels)

    def relabel(self, mapping) -> "DetectionGroup":
        """Apply the same label mapping to every member."""
        return self._apply("relabel", mapping)

    def compact(self) -> "DetectionGroup":
        """Compact each member's own active class registry."""
        return self._apply("compact")

    def pack(self) -> "DetectionGroup":
        """Pack annotation storage for every member."""
        return self._apply("pack")

    def unpack(self) -> "DetectionGroup":
        """Unpack annotation storage for every member."""
        return self._apply("unpack")


__all__ = ["build_detections", "Box", "Detection", "Detections", "DetectionGroup"]
