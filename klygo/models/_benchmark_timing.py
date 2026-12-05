"""Scoped stage timing without modifying backend outputs or native model weights."""

from collections import defaultdict
from contextlib import contextmanager
import threading
import time

from . import utils

_STAGES = (
    "preprocess",
    "transfer",
    "native_call",
    "native_postprocess",
    "output_conversion",
)
_MISSING = object()


class _CallProxy:
    def __init__(self, value, recorder, stage, methods=None):
        self.value, self.recorder, self.stage = value, recorder, stage
        self.methods = methods or {}

    @property
    def __class__(self):
        return self.value.__class__

    def __call__(self, *args, **kwargs):
        return self.recorder.call(self.stage, self.value, *args, **kwargs)

    def __getattr__(self, name):
        value = getattr(self.value, name)
        stage = self.methods.get(name)
        if stage is not None and callable(value):
            return lambda *args, **kwargs: self.recorder.call(
                stage, value, *args, **kwargs
            )
        return value


class StageTiming:
    """Exclusive synchronous Python API boundaries; graph-internal stages stay integrated."""

    def __init__(self, model, enabled=True):
        self.enabled = enabled
        self.synchronize = utils._benchmark_runtime(model.model)[1]
        self.values = defaultdict(list)
        self.local = threading.local()
        self.lock = threading.Lock()

    @contextmanager
    def measure(self, name):
        if not self.enabled:
            yield
            return
        stack = getattr(self.local, "stack", None)
        if stack is None:
            stack = self.local.stack = []
        self.synchronize()
        entry = [time.perf_counter(), 0.0]
        stack.append(entry)
        try:
            yield
        finally:
            self.synchronize()
            elapsed = time.perf_counter() - entry[0]
            stack.pop()
            with self.lock:
                self.values[name].append(max(0.0, elapsed - entry[1]))
            if stack:
                stack[-1][1] += elapsed

    @contextmanager
    def suspend(self):
        previous = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = previous

    def call(self, name, callback, *args, **kwargs):
        with self.measure(name):
            return callback(*args, **kwargs)

    @contextmanager
    def instrument(self, model):
        patches = []

        def replace(name, stage, methods=None):
            value = getattr(model, name, None)
            if value is None:
                return
            previous = model.__dict__.get(name, _MISSING)
            patches.append((name, previous))
            setattr(model, name, _CallProxy(value, self, stage, methods))

        try:
            replace("transform_hook", "preprocess")
            replace("input_hook", "transfer")
            replace(
                "prompt_hook",
                "preprocess",
                {"prepare": "preprocess", "format": "preprocess"},
            )
            replace("output_hook", "output_conversion")
            replace(
                "processor",
                "preprocess",
                {
                    "py_apply_chat_template": "preprocess",
                    "process_vision_info": "preprocess",
                    "post_process_grounded_object_detection": "native_postprocess",
                    "batch_decode": "native_postprocess",
                    "post_process_generation": "native_postprocess",
                },
            )
            replace(
                "model",
                "native_call",
                {
                    "predict": "native_call",
                    "generate": "native_call",
                    "test_step": "native_call",
                    "decode_predictions": "native_postprocess",
                },
            )
            replace("signature", "native_call")
            replace("_pack_detection", "output_conversion")
            yield self
        finally:
            for name, previous in reversed(patches):
                if previous is _MISSING:
                    delattr(model, name)
                else:
                    setattr(model, name, previous)

    def report(self):
        result = {}
        for name in _STAGES:
            samples = self.values[name]
            result[name] = {
                "seconds": sum(samples) if samples else None,
                "calls": len(samples),
                "mean_ms": 1000 * sum(samples) / len(samples) if samples else None,
                "status": "MEASURED" if samples else "INTEGRATED_OR_NOT_APPLICABLE",
            }
        return {
            "stages": result,
            "scope": "exclusive synchronized Python API boundaries; native_call may include graph/predictor-internal preprocessing and postprocessing",
            "profiling_separate_from_throughput": True,
        }
