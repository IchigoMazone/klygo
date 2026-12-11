import builtins
import importlib
import math
from numbers import Integral
import os
import random
import tempfile
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union, Optional, Generator, Iterable, Callable, Iterator

import cv2 as cv
import numpy as np
from PIL import Image

from klygo.utils.progress import ProgressBar
from klygo.validators import validate_type, validate_count
from klygo import archive, files


def _optional_torch(required: bool = False):
    """Load PyTorch only for media operations that explicitly need tensors."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        if required:
            raise ImportError(
                "PyTorch tensor conversion requires the 'torch' extra. "
                "Install it using 'pip install \"klygo[torch]\"'."
            ) from exc
        return None

IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

VIDEO_SUFFIXES = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".webm",
}


def _operation_size(operation: Any, size: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """Return lazy output dimensions for a known preprocessing operation."""
    if size is None or not getattr(operation, "changes_geometry", False):
        return size
    width, height = size
    params = operation.params
    if operation.name == "crop":
        left, top, right, bottom = params["box"]
        return max(0, right - left), max(0, bottom - top)
    if operation.name in ("resize", "thumbnail", "contain") and params.get("keep_ratio", operation.name != "resize"):
        target_width, target_height = params["size"]
        scale = min(target_width / max(1, width), target_height / max(1, height))
        return max(1, round(width * scale)), max(1, round(height * scale))
    if operation.name in ("resize", "fit", "cover", "letterbox", "center_crop"):
        return tuple(params["size"])
    if operation.name == "pad":
        padding = params["padding"]
        if isinstance(padding, int):
            left = top = right = bottom = padding
        elif len(padding) == 2:
            left = right = padding[0]
            top = bottom = padding[1]
        else:
            left, top, right, bottom = padding
        return width + left + right, height + top + bottom
    if operation.name in ("affine", "perspective", "warp") and params.get("size"):
        return tuple(params["size"])
    if operation.name == "transpose" and params.get("method") in (
        "rotate_90", "rotate_270", "transpose", "transverse",
    ):
        return height, width
    return None


# =========================================================================
# 0A. VideoReader: Smart Sequential & Random Access Video Seeker
# =========================================================================

class VideoReader:
    """Read video frames through one reusable OpenCV capture.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing video path.

    Returns
    -------
    VideoReader
        Open reader; call close() to release the capture.

    Raises
    ------
    FileNotFoundError
        The video is missing or unreadable."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = files.resolve(path)
        if not files.exists(self.path):
            raise FileNotFoundError(f"Could not find video file: {self.path}")

        # Probe video metadata once during initialization
        cap = cv.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {self.path}")

        self.total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0)
        self.fps = float(cap.get(cv.CAP_PROP_FPS) or 30.0)
        self.width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()

        self._cap: Optional[cv.VideoCapture] = None
        self._current_pos: int = 0
        self._lock = threading.Lock()

    @property
    def cap(self) -> cv.VideoCapture:
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv.VideoCapture(str(self.path))
            self._current_pos = 0
        return self._cap

    def read_frame(self, index: int) -> Optional[np.ndarray]:
        """
        Read frame pixels at `index` using accurate frame seeking.
        """
        with self._lock:
            if index < 0 or (self.total_frames > 0 and index >= self.total_frames):
                return None

            c = self.cap
            # Nearby forward samples are cheaper to reach by advancing the
            # decoder than by seeking back to a keyframe for every sample.
            if 0 < index - self._current_pos <= 32:
                while self._current_pos < index:
                    if not c.grab():
                        break
                    self._current_pos += 1
            if self._current_pos != index:
                c.set(cv.CAP_PROP_POS_FRAMES, index)
                self._current_pos = index

            ret, frame = c.read()
            if ret:
                self._current_pos += 1
                return frame

            # Retry seek once if stream synchronization is lost.
            c.set(cv.CAP_PROP_POS_FRAMES, index)
            ret, frame = c.read()
            if ret:
                self._current_pos = index + 1
                return frame

            return None

    def close(self) -> None:
        if getattr(self, "_cap", None) is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def __del__(self) -> None:
        self.close()


# =========================================================================
# 0B. LazyImage: Zero-RAM URL/Path/Frame Proxy (PIL + NumPy Hybrid)
# =========================================================================

class LazyImage(Image.Image):
    """Represent source pixels without decoding them until requested.

    Parameters
    ----------
    source : str, pathlib.Path, or LazyImage
        Source file or another lazy frame reference.

    Returns
    -------
    LazyImage
        Lazy image proxy with conversion and crop methods."""

    def __init__(
        self,
        path: Union[str, Path, "LazyImage"],
        backend: str = "pil",
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        frame_index: Optional[int] = None,
        reader: Optional[VideoReader] = None,
    ) -> None:
        self._im = None
        self._image: Optional[Union[Image.Image, np.ndarray]] = None
        self._processed_cache: Optional[Any] = None
        self._cached_size: Optional[Tuple[int, int]] = None
        self._cached_mode: str = "RGB"
        self._instructions: List[Tuple[str, tuple, dict]] = []
        self._preprocessing_ops: List[Any] = []
        self._preprocessing_trace: List[Dict[str, Any]] = []
        self._preprocessing_original_size: Optional[Tuple[int, int]] = None

        if isinstance(path, LazyImage):
            self._path = path.path
            self._url = path.url
            self.backend = path.backend
            self.frame_index = path.frame_index if frame_index is None else frame_index
            self.reader = path.reader if reader is None else reader
            self._instructions = list(path._instructions)
            self._preprocessing_ops = list(path._preprocessing_ops)
            self._preprocessing_trace = [dict(item) for item in path._preprocessing_trace]
            self._preprocessing_original_size = path._preprocessing_original_size
            self._cached_mode = path._cached_mode
            self._cached_size = path._cached_size
            if path.crop_box is not None and crop_box is not None:
                ox1, oy1, _, _ = path.crop_box
                x1, y1, x2, y2 = crop_box
                self._crop_box = (ox1 + x1, oy1 + y1, ox1 + x2, oy1 + y2)
            else:
                self._crop_box = crop_box or path.crop_box
        else:
            self._path = files.resolve(path)
            self._url = str(self._path)
            self.backend = backend.lower()
            self.frame_index = frame_index
            self.reader = reader
            self._crop_box = tuple(int(x) for x in crop_box) if crop_box is not None else None

    @property
    def path(self) -> Path:
        """Path to source image or video file."""
        return self._path

    @path.setter
    def path(self, new_path: Union[str, Path]) -> None:
        self._path = files.resolve(new_path)
        self._url = str(self._path)
        self._image = None
        self._processed_cache = None
        self._cached_size = None

    @property
    def url(self) -> str:
        """Source image or video URL/path."""
        return self._url

    @url.setter
    def url(self, new_url: Union[str, Path]) -> None:
        self.path = new_url

    @property
    def crop_box(self) -> Optional[Tuple[int, int, int, int]]:
        """Bounding box crop coordinates (xmin, ymin, xmax, ymax)."""
        return self._crop_box

    @crop_box.setter
    def crop_box(self, box: Optional[Tuple[int, int, int, int]]) -> None:
        self._crop_box = tuple(int(x) for x in box) if box is not None else None
        self._image = None
        self._processed_cache = None
        self._cached_size = None

    def load(self, cache: bool = True) -> Union[Image.Image, np.ndarray]:
        """Materialize image or video frame pixels from disk into RAM."""
        if self._image is not None:
            return self._image

        result = None
        if self.frame_index is not None:
            # Video frame decoding via reader
            if self.reader is None:
                self.reader = VideoReader(self.path)
            frame = self.reader.read_frame(self.frame_index)
            if frame is None:
                raise IndexError(f"Could not read frame {self.frame_index} from video {self.path}")

            if self.crop_box is not None:
                x1, y1, x2, y2 = self.crop_box
                h_max, w_max = frame.shape[:2]
                frame = frame[max(0, y1):min(h_max, y2), max(0, x1):min(w_max, x2)]

            if self.backend == "opencv":
                result = frame
            else:
                result = Image.fromarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
        elif self.backend == "opencv":
            arr = cv.imread(str(self.path), cv.IMREAD_COLOR)
            if arr is None:
                raise FileNotFoundError(f"Could not read image file: {self.path}")
            if self.crop_box is not None:
                x1, y1, x2, y2 = self.crop_box
                arr = arr[max(0, y1):min(arr.shape[0], y2), max(0, x1):min(arr.shape[1], x2)]
            result = arr
        else:
            with Image.open(self.path) as source_image:
                source_image = source_image.convert("RGB")
                if self.crop_box is not None:
                    source_image = source_image.crop(self.crop_box)
                result = source_image

        if cache:
            self._image = result
            if not self._preprocessing_ops:
                if isinstance(result, np.ndarray):
                    self._cached_size = (result.shape[1], result.shape[0])
                else:
                    self._cached_size = result.size
        return result

    def unload(self) -> None:
        """Release pixel memory and revert proxy to unloaded state."""
        self._image = None
        self._processed_cache = None

    @property
    def is_loaded(self) -> bool:
        """Check whether pixel data is currently loaded in memory."""
        return self._image is not None

    @property
    def image(self) -> Union[Image.Image, np.ndarray]:
        """Access or assign underlying pixel image data."""
        return self.load()

    @image.setter
    def image(self, value: Union[Image.Image, np.ndarray, "LazyImage"]) -> None:
        self._processed_cache = None
        if isinstance(value, LazyImage):
            self._image = value.load()
            self.path = value.path
            self.url = value.url
            self.frame_index = value.frame_index
            self.reader = value.reader
            self._cached_size = value.size
            self.crop_box = value.crop_box
        elif isinstance(value, Image.Image):
            self._image = value
            self._cached_size = value.size
            self._crop_box = None
        elif isinstance(value, np.ndarray):
            self._image = value
            self._cached_size = (value.shape[1], value.shape[0])
            self._crop_box = None
        else:
            raise TypeError(f"Expected PIL.Image.Image, np.ndarray, or LazyImage, got {type(value)}")

    @property
    def im(self):
        return self.to_pil().im

    @property
    def info(self) -> dict:
        return getattr(self.to_pil(), "info", {})

    @property
    def format(self) -> Optional[str]:
        return getattr(self.to_pil(), "format", None)

    @property
    def palette(self):
        return getattr(self.to_pil(), "palette", None)

    @property
    def size(self) -> Tuple[int, int]:
        """Dimensions (width, height) following PIL convention without decoding pixels."""
        if self._cached_size is not None:
            return self._cached_size
        if self.crop_box is not None:
            return (max(0, self.crop_box[2] - self.crop_box[0]), max(0, self.crop_box[3] - self.crop_box[1]))
        if self._image is not None:
            if isinstance(self._image, Image.Image):
                self._cached_size = self._image.size
            else:
                self._cached_size = (self._image.shape[1], self._image.shape[0])
            return self._cached_size
        if self.frame_index is not None:
            if self.reader is not None:
                self._cached_size = (self.reader.width, self.reader.height)
                return self._cached_size
            try:
                self.reader = VideoReader(self.path)
                self._cached_size = (self.reader.width, self.reader.height)
                return self._cached_size
            except Exception:
                return (0, 0)
        try:
            with Image.open(self.path) as im:
                self._cached_size = im.size
                return self._cached_size
        except Exception:
            return (0, 0)

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

    @property
    def shape(self) -> Tuple[int, ...]:
        """Dimensions (height, width, channels) following NumPy ndarray convention."""
        if self.mode in ("L", "1", "I", "F"):
            return (self.height, self.width)
        elif self.mode == "RGBA":
            return (self.height, self.width, 4)
        return (self.height, self.width, 3)

    @property
    def dtype(self) -> np.dtype:
        """NumPy data type (uint8)."""
        return np.dtype("uint8")

    @property
    def mode(self) -> str:
        return self._cached_mode

    def to_pil(self, cache: bool = False) -> Image.Image:
        """Materialize the pipeline as a PIL image; optionally cache its result."""
        if not self._instructions and not self._preprocessing_ops:
            loaded = self.load(cache=cache)
            if isinstance(loaded, Image.Image):
                return loaded.copy()
            return Image.fromarray(cv.cvtColor(loaded, cv.COLOR_BGR2RGB))

        from klygo.preprocessing.core import _to_pil

        return _to_pil(self._execute_preprocessing(cache=cache))

    def to_array(self, cache: bool = False) -> np.ndarray:
        """Materialize the pipeline as a NumPy array; optionally cache its result."""
        from klygo.preprocessing.core import _to_array

        return _to_array(self._execute_preprocessing(cache=cache))

    def _execute_preprocessing(self, cache: bool = False) -> Any:
        """Decode and apply queued operations, reusing the result when cached."""
        if cache and self._processed_cache is not None:
            return self._processed_cache
        loaded = self.load(cache=cache)
        if isinstance(loaded, Image.Image):
            result: Any = loaded
        else:
            result = Image.fromarray(cv.cvtColor(loaded, cv.COLOR_BGR2RGB))

        for op, args, kwargs in self._instructions:
            result = getattr(result, op)(*args, **kwargs)

        if self._preprocessing_ops:
            from klygo.preprocessing.core import execute_pipeline

            trace: List[Dict[str, Any]] = []
            result, trace = execute_pipeline(result, self._preprocessing_ops, trace)
            self._preprocessing_trace = trace
            if isinstance(result, Image.Image):
                self._cached_size = result.size
                self._cached_mode = result.mode
                try:
                    result._preprocessing_trace = list(self._preprocessing_trace)
                except Exception:
                    pass
            elif isinstance(result, np.ndarray) and result.ndim >= 2:
                self._cached_size = (int(result.shape[1]), int(result.shape[0]))
        else:
            self._preprocessing_trace = []
        if cache:
            self._processed_cache = result
        return result

    def transform(self, operation_or_pipeline: Any) -> "LazyImage":
        """Apply a callable transform or pipeline to this image lazily."""
        if callable(operation_or_pipeline):
            return operation_or_pipeline(self)
        from klygo.preprocessing import apply

        return apply(self, operation_or_pipeline)

    @property
    def trace(self) -> List[Dict[str, Any]]:
        return [dict(item) for item in self._preprocessing_trace]

    def lazy_crop(self, box: Tuple[int, int, int, int]) -> "LazyImage":
        """
        Zero-RAM Lazy Cropping: Create a cropped sub-image proxy without allocating pixels.
        Only crop coordinates and source image references are recorded.
        """
        if self._preprocessing_ops:
            from klygo.preprocessing import crop

            return crop(box)(self)
        return LazyImage(
            self,
            backend=self.backend,
            crop_box=box,
            frame_index=self.frame_index,
            reader=self.reader,
        )

    def crop(self, *args, lazy: Optional[bool] = None, **kwargs) -> Union["LazyImage", Image.Image]:
        """
        Crop image.

        By default operates via Zero-RAM lazy cropping: returns a new LazyImage
        maintaining URL/path/frame_index without decoding pixels into RAM.
        When lazy=False is explicitly specified, materializes and returns a PIL Image.
        """
        if lazy is False:
            return self.to_pil().crop(*args, **kwargs)

        box = None
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            box = tuple(int(x) for x in args[0])
        elif len(args) == 4:
            box = tuple(int(x) for x in args)
        elif "box" in kwargs:
            box = tuple(int(x) for x in kwargs["box"])

        if box is not None and len(box) == 4:
            if self._preprocessing_ops:
                from klygo.preprocessing import crop

                return crop(box)(self)
            return self.lazy_crop(box)

        return self.to_pil().crop(*args, **kwargs)

    def __array__(self, dtype=None) -> np.ndarray:
        """Support automatic conversion via np.array(lazy_img)."""
        arr = self.to_array()
        if dtype is not None:
            return arr.astype(dtype)
        return arr

    @property
    def __array_interface__(self):
        return self.to_pil(cache=False).__array_interface__

    def __getattr__(self, name: str) -> Any:
        """Forward attribute and method lookups to the materialized image."""
        loaded = self.load()
        return getattr(loaded, name)

    def __fspath__(self) -> str:
        return str(self.path)

    def __str__(self) -> str:
        return str(self.path)

    def __repr__(self) -> str:
        status = "loaded" if self._image is not None else "unloaded"
        w, h = self.size
        crop_info = f" crop={self.crop_box}" if self.crop_box is not None else ""
        frame_info = f" frame={self.frame_index}" if self.frame_index is not None else ""
        return f"<LazyImage [{status}] url='{files.name(self.path)}'{frame_info}{crop_info} size=({w}, {h})>"


