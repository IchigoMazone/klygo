"""Representative benchmark: real labels, three execution paths and separate profiling."""

from contextlib import contextmanager, nullcontext
from itertools import product
import math
import statistics
import tempfile
import time

from klygo import files, validators
from . import utils
from ._benchmark import (
    _Store,
    _plain,
    _environment,
    _weights,
    _seeded,
    _seeds,
    _seed_metadata,
)
from ._benchmark_logging import _validate_logging
from ._benchmark_data import _resolve_data
from ._benchmark_accuracy import accuracy
from ._benchmark_adapters import NativeAdapter, complete_native
from ._benchmark_timing import StageTiming
from ._benchmark_resources import Resources
from .detection.results import Detections

PATHS = ("raw", "native", "managed")


def _values(value, name, minimum=1, boolean=False):
    values = list(value) if isinstance(value, (list, tuple)) else [value]
    if not values:
        raise ValueError(f"{name} must not be empty")
    for item in values:
        if boolean:
            validators.validate_type(item, bool, name)
        else:
            validators.validate_count(item, name, minimum=minimum)
    return list(dict.fromkeys(values))


def validate(
    iterations=None,
    warmup=None,
    batch=1,
    workers=1,
    prefetch=1,
    stream=(False, True),
    paths=None,
    modules=None,
    video_source=None,
):
    iterations = 3 if iterations is None else iterations
    warmup = 5 if warmup is None else warmup
    validators.validate_count(iterations, "iterations")
    validators.validate_count(warmup, "warmup", minimum=0)
    if modules is not None or video_source is not None:
        raise ValueError(
            "Representative uses paths and a labeled source/target, not compatibility modules/video_source"
        )
    selected = list(PATHS if paths is None else paths)
    if (
        not selected
        or isinstance(paths, str)
        or len(set(selected)) != len(selected)
        or set(selected) - set(PATHS)
    ):
        raise ValueError("paths must be unique values from raw, native and managed")
    return (
        iterations,
        warmup,
        _values(batch, "batch"),
        _values(workers, "workers", 0),
        _values(prefetch, "prefetch", 0),
        _values(stream, "stream", boolean=True),
        selected,
    )


def _stats(seconds):
    if not seconds:
        raise ValueError("No completed measurement samples")
    ordered = sorted(seconds)
    return {
        "mean_ms": 1000 * statistics.mean(seconds),
        "median_ms": 1000 * statistics.median(seconds),
        "p95_ms": 1000 * ordered[math.ceil(0.95 * len(ordered)) - 1],
        "p99_ms": 1000 * ordered[math.ceil(0.99 * len(ordered)) - 1],
        "std_ms": 1000 * statistics.pstdev(seconds),
        "samples": len(seconds),
    }


def _prompt(model, prompt, truth):
    if prompt is not None:
        return prompt
    name = " ".join(cls.__name__ for cls in type(model).__mro__)
    if "Florence2" in name:
        return "<OD>"
    if "LocateAnything" in name:
        return ["person"]
    if "GroundingDino" in name or "YOLOWorld" in name:
        return list(truth.names.values())
    return None


def _raw(model, adapter, images, prompt, batch, options, trace):
    elapsed, ready, frames, ttfo = [], [], [], []
    sync = utils._benchmark_runtime(model.model)[1]
    boundary = None
    for start in range(0, len(images), batch):
        part = images[start : start + batch]
        prepared = None
        # Evaluation context is separate from the measured forward call.
        with trace.suspend():
            prepared = adapter.prepare(part, prompt, StageTiming(model, enabled=False))
        sync()
        begin = time.perf_counter()
        raw = complete_native(
            model.predict(
                part,
                prompt=prompt,
                raw=True,
                verbose=False,
                **options,
            )
        )
        sync()
        call_seconds = time.perf_counter() - begin
        ttfo.append(call_seconds)
        conversion_start = time.perf_counter()
        with trace.suspend():
            output = list(prepared.convert(raw))
        if len(output) != len(part):
            raise AssertionError(
                "Native adapter must return one detection frame per image"
            )
        frames.extend(output)
        sync()
        ready.append((call_seconds + time.perf_counter() - conversion_start, len(part)))
        elapsed.append((call_seconds, len(part)))
        boundary = (
            "predict(raw=True) on caller-provided decoded image batches; external image "
            "preparation and evaluation-context setup excluded, forward hooks included"
        )
    return (
        frames,
        elapsed,
        ready,
        ttfo[0],
        boundary,
        sum(duration for duration, _ in elapsed),
    )


@contextmanager
def _batch_samples(model, samples, sync):
    previous = model.__dict__.get("_infer_batch")
    callback = model._infer_batch

    def measured(*args, **kwargs):
        images = kwargs.get("images", args[0] if args else ())
        sync()
        begin = time.perf_counter()
        try:
            return callback(*args, **kwargs)
        finally:
            sync()
            samples.append((time.perf_counter() - begin, len(images)))

    model._infer_batch = measured
    try:
        yield
    finally:
        if previous is None:
            delattr(model, "_infer_batch")
        else:
            model._infer_batch = previous


def _native(
    model,
    adapter,
    images,
    prompt,
    batch,
    workers,
    prefetch,
    stream,
    options,
    profile=None,
):
    sync = utils._benchmark_runtime(model.model)[1]
    samples, payloads = [], []
    sync()
    begin = time.perf_counter()
    first = None
    result = None
    with _batch_samples(model, samples, sync):
        try:
            result = model.predict(
                images,
                prompt=prompt,
                native=True,
                batch=batch,
                workers=workers,
                prefetch=prefetch,
                stream=stream,
                verbose=False,
                **options,
            )
            if stream:
                for payload in result:
                    payloads.append(complete_native(payload))
                    if first is None:
                        sync()
                        first = time.perf_counter() - begin
            else:
                parts = [result] if len(images) <= batch else result
                payloads = [complete_native(payload) for payload in parts]
            sync()
            seconds = time.perf_counter() - begin
            if first is None:
                first = seconds
        finally:
            if stream and result is not None:
                result.close()
    # Evaluation conversion never replaces the public native payload.
    converted = time.perf_counter()
    frames = []
    with profile.suspend() if profile is not None else nullcontext():
        trace = StageTiming(model, enabled=False)
        for index, payload in enumerate(payloads):
            part = images[index * batch : (index + 1) * batch]
            context = adapter.prepare(part, prompt, trace)
            frames.extend(context.convert(payload))
    sync()
    ready_seconds = seconds + time.perf_counter() - converted
    return (
        frames,
        samples,
        [(ready_seconds, len(images))],
        first,
        "Native shared Media pipeline; evaluation context and conversion are "
        "outside inference timing and included in ready time",
        seconds,
    )


def _managed(model, images, prompt, batch, workers, prefetch, stream, options):
    sync = utils._benchmark_runtime(model.model)[1]
    samples, frames = [], []
    sync()
    begin = time.perf_counter()
    with _batch_samples(model, samples, sync):
        result = model.predict(
            images,
            prompt=prompt,
            batch=batch,
            workers=workers,
            prefetch=prefetch,
            stream=stream,
            verbose=False,
            **options,
        )
        first = None
        try:
            for frame in result:
                frames.append(frame)
                if first is None:
                    sync()
                    first = time.perf_counter() - begin
            sync()
            elapsed = time.perf_counter() - begin
        finally:
            result.close()
    return (
        frames,
        samples,
        list(samples),
        first,
        "managed prediction on decoded inputs, including output construction; latency samples are completed inference-batch averages, throughput includes scheduling",
        elapsed,
    )


def representative(
    model,
    source,
    *,
    target=None,
    prompt=None,
    iterations=None,
    warmup=None,
    batch=1,
    workers=1,
    prefetch=1,
    stream=(False, True),
    paths=None,
    modules=None,
    video_source=None,
    seed=42,
    save=None,
    resume=False,
    verbose=True,
    max_log_lines=25,
    log_interval=1,
    save_outputs=False,
    save_logs=True,
    log_timezone=None,
    log_color=False,
    options=None,
):
    counts = validate(
        iterations,
        warmup,
        batch,
        workers,
        prefetch,
        stream,
        paths,
        modules,
        video_source,
    )
    iterations, warmup, batches, worker_values, prefetch_values, streams, selected = (
        counts
    )
    _validate_logging(max_log_lines, log_interval, log_timezone, log_color)
    _seeds(seed)
    validators.validate_type(seed, int, "seed")
    for key, value in (
        ("resume", resume),
        ("verbose", verbose),
        ("save_outputs", save_outputs),
        ("save_logs", save_logs),
    ):
        validators.validate_type(value, bool, key)
    if (resume or save_outputs) and save is None:
        raise ValueError("resume and save_outputs require a save directory")
    adapter = NativeAdapter(model)
    images, truth, data = _resolve_data(source, target)
    prompt = _prompt(model, prompt, truth)
    options = dict(options or {})
    # Resolve once and preserve the exact caller configuration across all paths.
    metadata, effective = model._resolve_prediction(prompt, options)
    runtime_backend, _ = utils._benchmark_runtime(model.model)
    with tempfile.TemporaryDirectory(prefix="klygo-representative-") as temporary:
        root = files.path(save if save is not None else temporary)
        manifest = {
            "inference_contract": "raw-forward-native-media-v1",
            "concurrency_contract": "instance-isolated-v1",
            "preset": "representative",
            "data": data,
            "seed": seed,
            **_seed_metadata(),
            "model": _plain(model._metadata.to_dict(), content=True),
            "weights": _weights(model),
            "prompt": _plain(effective),
            "options": _plain(options),
            "iterations": iterations,
            "warmup_batches": warmup,
            "batch": batches,
            "workers": worker_values,
            "prefetch": prefetch_values,
            "stream": streams,
            "paths": selected,
            "save_outputs": save_outputs,
            "environment": _environment(),
        }
        store = _Store(
            root,
            manifest,
            resume,
            verbose,
            max_log_lines,
            log_interval,
            save_logs=bool(save_logs and save is not None),
            log_timezone=log_timezone,
            log_color=log_color,
        )

        def measure(path, b, w, p, streaming, case_id):
            first_frames = None
            call_samples, ready_samples, throughput, first_output = [], [], [], []
            ready_throughput = []
            native_boundaries = None
            with _seeded(seed), Resources(runtime_backend) as resources:
                with model._isolated_prediction_state(), model._use_metadata(metadata):
                    for index in range(warmup):
                        part = images[(index * b) % len(images) :][:b]
                        if path == "native":
                            _native(
                                model,
                                adapter,
                                part,
                                effective,
                                b,
                                w,
                                p,
                                streaming,
                                options,
                            )
                        elif path == "managed":
                            _managed(
                                model, part, effective, b, w, p, streaming, options
                            )
                        else:
                            _raw(
                                model,
                                adapter,
                                part,
                                effective,
                                b,
                                options,
                                StageTiming(model, False),
                            )
                    for repeat in range(iterations):
                        store.progress.update(
                            f"RUNNING {case_id} repeat {repeat + 1}/{iterations}"
                        )
                        with _seeded(seed):
                            if path == "native":
                                result = _native(
                                    model,
                                    adapter,
                                    images,
                                    effective,
                                    b,
                                    w,
                                    p,
                                    streaming,
                                    options,
                                )
                            elif path == "managed":
                                result = _managed(
                                    model,
                                    images,
                                    effective,
                                    b,
                                    w,
                                    p,
                                    streaming,
                                    options,
                                )
                            else:
                                result = _raw(
                                    model,
                                    adapter,
                                    images,
                                    effective,
                                    b,
                                    options,
                                    StageTiming(model, False),
                                )
                        (
                            frames,
                            measured,
                            ready,
                            ttfo,
                            native_boundaries,
                            measurement_seconds,
                        ) = result
                        if len(frames) != len(images):
                            raise AssertionError(
                                "Representative output frame count changed"
                            )
                        call_samples.extend(
                            duration / count for duration, count in measured
                        )
                        ready_samples.extend(
                            duration / count for duration, count in ready
                        )
                        throughput.append(len(images) / measurement_seconds)
                        ready_seconds = (
                            measurement_seconds
                            if path == "managed"
                            else sum(duration for duration, _ in ready)
                        )
                        ready_throughput.append(len(images) / ready_seconds)
                        first_output.append(ttfo)
                        if first_frames is None:
                            first_frames = frames
                    profile = StageTiming(model)
                    profile_begin = time.perf_counter()
                    with _seeded(seed):
                        if path == "raw":
                            with profile.instrument(model):
                                _raw(
                                    model,
                                    adapter,
                                    images,
                                    effective,
                                    b,
                                    options,
                                    profile,
                                )
                        else:
                            with profile.instrument(model):
                                if path == "managed":
                                    _managed(
                                        model,
                                        images,
                                        effective,
                                        b,
                                        0,
                                        0,
                                        False,
                                        options,
                                    )
                                else:
                                    _native(
                                        model,
                                        adapter,
                                        images,
                                        effective,
                                        b,
                                        0,
                                        0,
                                        False,
                                        options,
                                        profile=profile,
                                    )
                    profile_seconds = time.perf_counter() - profile_begin
            report = {
                "path": path,
                "batch": b,
                "workers": w,
                "prefetch": p,
                "stream": streaming,
                "images": len(images),
                "iterations": iterations,
                "seed": seed,
                **_seed_metadata(),
                "latency_normalized_per_image": _stats(call_samples),
                "throughput_images_per_second": {
                    "mean": statistics.mean(throughput),
                    "median": statistics.median(throughput),
                    "runs": throughput,
                },
                "ready_throughput_images_per_second": {
                    "mean": statistics.mean(ready_throughput),
                    "runs": ready_throughput,
                },
                "time_to_first_output": _stats(first_output),
                "ready_latency_normalized_per_image": _stats(ready_samples),
                "measurement_scope": native_boundaries,
                "runtime_backend": runtime_backend,
                "resources": resources.report(),
                "profile": {
                    **profile.report(),
                    "wall_seconds": profile_seconds,
                    "evaluation_conversion_profiled": False,
                },
                "accuracy": accuracy(first_frames, truth),
                "accuracy_repeat": 0,
            }
            if save_outputs:
                destination = root / "outputs" / case_id.replace("/", "_")
                Detections(first_frames).save_images(
                    destination, extension=".png", overwrite=True
                )
                report["artifact"] = files.as_posix(destination.relative_to(root))
            return report

        try:
            with model._isolated_prediction_state():
                for path in selected:
                    controls = (
                        product(batches, worker_values, prefetch_values, streams)
                        if path != "raw"
                        else ((b, 0, 0, False) for b in batches)
                    )
                    for b, w, p, streaming in controls:
                        name = f"{path}/batch{b}/workers{w}/prefetch{p}/stream{int(streaming)}"
                        store.case(
                            name,
                            lambda path=path, b=b, w=w, p=p, streaming=streaming, name=name: measure(
                                path, b, w, p, streaming, name
                            ),
                        )
            store.report["complete"] = True
            store.report["passed"] = all(
                row["status"] == "PASS" for row in store.report["cases"]
            )
            store.flush()
            files.save(
                root / "summary.json", store.report, overwrite=True, verbose=False
            )
            return store.report
        finally:
            store.close()
