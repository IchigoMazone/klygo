"""Sequential orchestration of the single-model benchmark API."""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
import gc
import multiprocessing
from subprocess import SubprocessError
import sys
import time
from types import SimpleNamespace

from klygo import files, validators
from .base import BaseModel
from ._benchmark_profiles import _profiles, _choices
from ._benchmark import (
    _Store,
    _digest,
    _environment,
    _plain,
    _seeded,
    _seeds,
    _validate_compatibility,
    _validate_output_saving,
    _images,
    _resolve_compatibility_inputs,
    _video,
)

from ._benchmark_logging import _Progress, _capture, _event_sink, _validate_logging
from ._benchmark_subprocess import _probe, _run_external, _transport
from ._benchmark_vram import PLACEMENT_FILE, _gpu_memory, _save_vram_devices, _vram_lines

__all__ = ["benchmark"]

_UNSET = object()
_TARGET_ERRORS = (KeyError, OSError, ValueError, RuntimeError, SubprocessError)
_BENCHMARK_DEFAULTS = {
    "preset": "compatibility",
    "seed": 42,
    "device": None,
    "dtype": None,
    "device_map": None,
    "allow_remote_code": False,
    "timeout": 600,
    "verbose": True,
    "max_log_lines": 25,
    "log_interval": 1,
    "save_outputs": False,
    "save_logs": True,
    "log_timezone": None,
    "log_color": False,
    "cache": True,
    "cache_dir": None,
}
benchmark_config = {}


def _resolve_benchmark_config(
    overrides, *, default_preset="compatibility", unset=_UNSET
):
    """Merge explicit call arguments, session benchmark.config, and defaults."""
    unknown_cfg = set(benchmark_config) - set(_BENCHMARK_DEFAULTS)
    if unknown_cfg:
        raise ValueError(
            f"Unsupported keys in models.benchmark.config: {sorted(unknown_cfg)}"
        )
    resolved = {}
    for key, default in _BENCHMARK_DEFAULTS.items():
        value = overrides[key]
        if value is not unset:
            resolved[key] = value
        elif key in benchmark_config:
            resolved[key] = benchmark_config[key]
        else:
            resolved[key] = default_preset if key == "preset" else default
    return resolved


def _candidates():
    from .load import _get_registry

    result = []
    for name, entry in _get_registry().items():
        if "option" not in entry:
            result.append(name)
        else:
            for option in entry["option"]:
                result.append(option)
    return result


def _representatives():
    """Choose one explicit concrete checkpoint per registered library."""
    return [
        "ultralytics/yolov8n",
        "huggingface/grounding-dino-tiny",
        "torchvision/faster-rcnn-mobilenet-v3-large-fpn",
        "detectron2/faster-rcnn-r50-fpn",
        "mmdet/rtmdet-tiny",
        "super-gradients/yolo-nas-s",
        "rfdetr/nano",
        "paddledetection/ppyoloe-plus-s-coco",
        "tensorflow/ssd-mobilenet-v2-320-coco",
        "keras-hub/dfine-nano-coco",
        "keras-cv/yolo-v8-m-pascalvoc",
        "torch/tiny-yolov2-voc",
        "keras/tiny-yolov2-voc",
    ]


def _status(error):
    if isinstance(error, (ImportError, ModuleNotFoundError)):
        return "SKIPPED_ENVIRONMENT"
    if isinstance(error, FileNotFoundError):
        return "SKIPPED_NOT_FOUND"
    if getattr(getattr(error, "response", None), "status_code", None) == 404:
        return "SKIPPED_NOT_FOUND"
    if isinstance(error, ValueError) and "does not exist in registry" in str(error):
        return "SKIPPED_NOT_FOUND"
    if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError":
        return "OOM"
    return "FAIL"


def _model_metadata(source):
    from .load import _resolve

    if isinstance(source, Mapping):
        return source
    if files.is_file(source) and files.extension(source).lower() == ".json":
        return files.load(source, verbose=False)
    return _resolve(source) or {}


def _registered_targets(named_models):
    from klygo import environments
    from klygo.environments._resources import layout_paths
    from ._environment import resolve_environment_profile

    if not files.is_file(layout_paths()["registry"]):
        return {}
    by_profile = {}
    targets = {}
    for name, model in named_models:
        try:
            metadata = _model_metadata(model)
        except (OSError, ValueError):
            # Let the normal loader report unreadable or invalid metadata.
            continue
        if not isinstance(metadata, Mapping):
            continue
        profile = resolve_environment_profile(metadata, source_id=model)
        if profile is None:
            continue
        if profile not in by_profile:
            try:
                by_profile[profile] = environments.get(profile)
            except KeyError:
                by_profile[profile] = None
        target = by_profile[profile]
        if target is not None:
            targets[name] = target
    return targets


@contextmanager
def _target_snapshot(target, folder):
    from klygo import environments

    with target.lease():
        current = environments.get(target.name)
        activation = current.environ
        yield current.python, activation, _probe(current, activation, folder)


def _run(
    model_source, loading, options, allow_remote_code, *,
    validate_profile=False, placement_path=None,
):
    """Load once and delegate once; all prediction checks belong to the instance."""
    from klygo import models

    model = report = None
    phase = "load"
    locate = False
    requested_map = None
    started = time.perf_counter()
    try:
        metadata = _model_metadata(model_source)
        locate = "LocateAnything" in str(metadata.get("class", ""))
        remote = (
            locate
            or loading.get("model_trust_remote_code")
            or loading.get("model", {}).get("trust_remote_code")
            or metadata.get("model", {}).get("trust_remote_code")
        )
        if remote and not allow_remote_code:
            return {
                "status": "SKIPPED_POLICY",
                "reason": "Remote model code requires allow_remote_code=True",
            }
        if validate_profile:
            from klygo import environments
            from ._environment import resolve_environment_profile, _validate_profile_dependencies

            profile = resolve_environment_profile(metadata, source_id=model_source)
            if profile is not None:
                try:
                    _validate_profile_dependencies(profile, environments.current())
                except RuntimeError as error:
                    return {
                        "status": "SKIPPED_ENVIRONMENT", "phase": "load",
                        "error_type": type(error).__name__, "reason": str(error),
                    }
        if locate and allow_remote_code:
            loading = {**loading, "model_trust_remote_code": True}
        requested_map = loading.get(
            "device_map",
            loading.get("model_device_map", loading.get("model", {}).get("device_map")),
        )
        if requested_map is not None:
            from .load import _resolve_class

            wrapper = _resolve_class(metadata.get("class", ""))
            if not getattr(wrapper, "_supports_device_map", False):
                return {
                    "status": "UNSUPPORTED",
                    "phase": "load",
                    "reason": "This wrapper does not support device_map",
                }
        with _seeded(options.get("seed", 42)):
            model = models.load(model_source, **loading)
        load_seconds = time.perf_counter() - started
        if placement_path is not None:
            _save_vram_devices(placement_path, model)
        from ._benchmark_logging import _sink

        sink = _sink.get()
        if sink is not None:
            label = (
                model_source.get("model_id")
                or model_source.get("class")
                or "custom-model"
                if isinstance(model_source, Mapping)
                else getattr(model_source, "model_id", model_source)
            )
            sink(f"LOADED {label} ({load_seconds:.2f}s)")
        phase = "benchmark"
        call_options = dict(options)
        report = model.benchmark(**call_options)
        passed = report.get("passed", True)
        outcome = {
            "status": "PASS" if passed else "FAIL",
            "report": report,
            "load_seconds": load_seconds,
            "seconds": time.perf_counter() - started,
        }
        if validate_profile:
            model_config = model.metadata.get("model", {})
            outcome["effective_runtime"] = {
                key: _plain(model_config[key])
                for key in ("device", "dtype", "device_map")
                if key in model_config
            }
        if not passed:
            failed = [
                f"{item.get('id')}: {item.get('reason') or item.get('status')}"
                for item in report.get("cases", [])
                if item.get("status")
                not in {"PASS", "EXPECTED_ERROR", "UNSUPPORTED", "SKIP"}
            ]
            if failed:
                outcome["phase"] = str(options.get("preset") or "benchmark")
                outcome["reason"] = "; ".join(failed)
        return outcome
    except Exception as error:
        status = _status(error)
        if (
            phase == "load"
            and locate
            and isinstance(error, RuntimeError)
            and ("requires CUDA-enabled PyTorch" in str(error))
        ):
            status = "SKIPPED_ENVIRONMENT"
        if (
            phase == "load"
            and locate
            and isinstance(error, ValueError)
            and ("lacks bfloat16 support" in str(error))
        ):
            status = "UNSUPPORTED"
        if (
            phase == "load"
            and requested_map is not None
            and isinstance(error, ValueError)
            and (
                ("does not support" in str(error) and "device_map" in str(error))
                or "_no_split_modules" in str(error)
            )
        ):
            status = "UNSUPPORTED"
        if phase != "load" and status in {"SKIPPED_ENVIRONMENT", "SKIPPED_NOT_FOUND"}:
            status = "FAIL"
        return {
            "status": status,
            "phase": phase,
            "error_type": type(error).__name__,
            "reason": str(error),
            "seconds": time.perf_counter() - started,
        }
    finally:
        if placement_path is not None:
            _save_vram_devices(placement_path, model, report)
        model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        keras = sys.modules.get("keras")
        if keras is not None:
            keras.backend.clear_session()
        paddle = sys.modules.get("paddle")
        if paddle is not None and paddle.device.is_compiled_with_cuda():
            paddle.device.cuda.empty_cache()


def _worker(connection, model_source, loading, options, allow_remote_code, placement_path=None):
    # Native libraries can bypass Python streams; suppress their file descriptors
    # in the disposable worker while relaying Python output and cases through IPC.
    import os

    with open(os.devnull, "w") as quiet:
        os.dup2(quiet.fileno(), 1)
        os.dup2(quiet.fileno(), 2)

    def send(message):
        connection.send({"kind": "progress", "message": message})

    from ._benchmark import _ISOLATED_WORKER

    token = _ISOLATED_WORKER.set(True)
    try:
        with _event_sink(send):
            progress = _Progress(False)
            label = (
                model_source.get("model_id")
                or model_source.get("class")
                or "custom-model"
                if isinstance(model_source, Mapping)
                else model_source
            )
            progress.update(f"LOADING {label}")
            with _capture(progress):
                outcome = _run(
                    model_source, loading, options, allow_remote_code,
                    placement_path=placement_path,
                )
            connection.send({"kind": "result", "outcome": outcome})
    finally:
        _ISOLATED_WORKER.reset(token)
        connection.close()


def _isolated(
    model_source, loading, options, allow_remote_code, timeout, progress, *, placement_path=None
):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker,
        args=(sender, model_source, loading, options, allow_remote_code, placement_path),
    )
    started = time.monotonic()
    process.start()
    sender.close()
    try:
        while True:
            if time.monotonic() - started >= timeout:
                return {
                    "status": "TIMEOUT",
                    "reason": f"Model job exceeded {timeout} seconds",
                    "seconds": time.monotonic() - started,
                }
            if receiver.poll(min(1, max(0.01, timeout - (time.monotonic() - started)))):
                try:
                    event = receiver.recv()
                    if event["kind"] == "result":
                        return event["outcome"]
                    progress.update(event["message"])
                    continue
                except EOFError:
                    return {
                        "status": "FAIL",
                        "reason": "Benchmark worker exited without a result",
                        "seconds": time.monotonic() - started,
                    }
            if time.monotonic() - started >= timeout:
                return {
                    "status": "TIMEOUT",
                    "reason": f"Model job exceeded {timeout} seconds",
                    "seconds": time.monotonic() - started,
                }
            if not process.is_alive():
                return {
                    "status": "FAIL",
                    "reason": f"Benchmark worker exited with code {process.exitcode}",
                    "seconds": time.monotonic() - started,
                }
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        receiver.close()
        process.close()


def benchmark(
    model_ids=None,
    *,
    source=None,
    preset=_UNSET,
    video_source=None,
    modules=None,
    seed=_UNSET,
    save=None,
    resume=False,
    load_options=None,
    device=_UNSET,
    dtype=_UNSET,
    device_map=_UNSET,
    allow_remote_code=_UNSET,
    raw=_UNSET,
    native=_UNSET,
    stream=_UNSET,
    packed=_UNSET,
    timeout=_UNSET,
    verbose=_UNSET,
    max_log_lines=_UNSET,
    log_interval=_UNSET,
    save_outputs=_UNSET,
    save_logs=_UNSET,
    log_timezone=_UNSET,
    log_color=_UNSET,
    cache=_UNSET,
    cache_dir=_UNSET,
    **kwargs,
):
    """Run each model/runtime configuration sequentially in an isolated worker.

    Parameters
    ----------
    model_ids : str, mapping or sequence, optional
        Concrete load names, JSON paths, or reloadable metadata mappings.
        None selects all concrete registry candidates, or one model per library
        for representative. Use model.benchmark() to measure a loaded model.
    source : object, optional
        Finite images forwarded to the instance API.
    preset : {"compatibility", "representative", None}, default="compatibility"
        Compatibility contracts, representative performance/mAP, or legacy latency.
        Representative source=None loads the shared real COCO128 dataset.
    video_source : path-like, optional
        Real video (at least 5 frames) for compatibility. When omitted alongside
        ``source=None``, downloads and caches the default compatibility inputs
        under ``cache_dir`` (or the current working directory).
    modules : sequence of str, optional
        Compatibility modules forwarded unchanged.
    seed : int or list of int, default=42
        Seeds form combinations with runtime choices. Each seed has its own result.
    save : path-like, optional
        Run directory containing JSON checkpoints and completion timestamps.
    resume : bool, default=False
        Resume matching checkpoints; successful jobs are reused.
    load_options : mapping, optional
        Per-load-name keyword mappings passed only to models.load.
    device, dtype, device_map : object or list, optional
        Common load-time runtime choices. Lists expand into combinations; non-null
        device_map choices run once per dtype with device=None. Per-model
        load_options replace these axes.
    allow_remote_code : bool, default=False
        Explicitly opt into the pinned Locate Anything remote implementation.
    timeout : float, default=600
        Hard deadline in seconds per string model job, including loading.
    verbose : bool, default=True
        Show progress in the current notebook or terminal. File logging is controlled separately.
    max_log_lines : int, default=25
        Maximum recent log lines retained in the live display.
    log_interval : float, default=1
        Display refresh interval in seconds; must be finite and positive.
    save_outputs : bool, default=False
        Save annotated compatibility outputs or representative case images.
        Requires save. No input media copies are retained.
    save_logs : bool, default=True
        Append timestamped progress log lines to ``benchmark.log`` inside ``save`` when ``save`` is set.
    log_timezone : int, float, tzinfo, or None, default=None
        UTC hour offset (e.g. ``7`` for UTC+7), ``tzinfo``, or ``None`` for local system time.
    log_color : bool, default=False
        Enable ANSI colorized status tags in interactive notebook and TTY logs.
    cache : bool, default=True
        Reuse cached default compatibility inputs when valid; re-download if missing, corrupted, or ``False``.
    cache_dir : path-like, optional
        Directory storing downloaded UUIDv4 dataset folders (defaults to the current directory ``"."`` when ``cache=True``). Disallowed when ``cache=False`` or when both ``source`` and ``video_source`` are provided.
    **kwargs : object
        Instance arguments, including iterations, warmup and prompt. Representative
        also accepts target, batch, workers, prefetch, stream and paths. Scheduling
        controls accept scalar/list values; paths defaults to raw/native/managed.

    Returns
    -------
    dict
        Manifest, one outcome per model/runtime configuration, counts, and coverage. Missing models,
        optional dependencies, failures, OOM and timeouts remain visible.

    Raises
    ------
    ValueError
        Invalid arguments, preset, or incompatible resume manifest.
    TypeError
        A loaded model instance or unsupported model source was provided.
    FileExistsError
        A checkpoint exists without resume=True.

    Notes
    -----
    Reloadable models use the registered environment matching their profile,
    or the current interpreter when no environment is registered. Use paths or
    JSON-compatible inputs and options for external jobs. In a Python script,
    call this function under an if __name__ == "__main__" guard. The level-3
    application preset is reserved for future implementation.
    """
    if "env" in kwargs:
        raise TypeError("models.benchmark() does not accept env; it selects environments by model profile")

    cfg = _resolve_benchmark_config(
        {
            "preset": preset,
            "seed": seed,
            "device": device,
            "dtype": dtype,
            "device_map": device_map,
            "allow_remote_code": allow_remote_code,
            "timeout": timeout,
            "verbose": verbose,
            "max_log_lines": max_log_lines,
            "log_interval": log_interval,
            "save_outputs": save_outputs,
            "save_logs": save_logs,
            "log_timezone": log_timezone,
            "log_color": log_color,
            "cache": cache,
            "cache_dir": cache_dir,
        },
        default_preset="compatibility",
    )
    preset = cfg["preset"]
    seed = cfg["seed"]
    device = cfg["device"]
    dtype = cfg["dtype"]
    device_map = cfg["device_map"]
    allow_remote_code = cfg["allow_remote_code"]
    timeout = cfg["timeout"]
    verbose = cfg["verbose"]
    max_log_lines = cfg["max_log_lines"]
    log_interval = cfg["log_interval"]
    save_outputs = cfg["save_outputs"]
    save_logs = cfg["save_logs"]
    log_timezone = cfg["log_timezone"]
    log_color = cfg["log_color"]
    cache = cfg["cache"]
    cache_dir = cfg["cache_dir"]

    _validate_logging(max_log_lines, log_interval, log_timezone, log_color)
    _validate_output_saving(save_outputs, preset, modules, save)
    if preset not in (None, "compatibility", "representative"):
        raise ValueError("Supported presets are None, compatibility and representative")
    compat_flags = {}
    if preset == "compatibility":
        raw = True if raw is _UNSET else raw
        native = True if native is _UNSET else native
        stream = True if stream is _UNSET else stream
        packed = True if packed is _UNSET else packed
        for flag_name, flag_val in (
            ("raw", raw),
            ("native", native),
            ("stream", stream),
            ("packed", packed),
        ):
            validators.validate_type(flag_val, bool, flag_name)
        compat_flags = {
            "raw": raw,
            "native": native,
            "stream": stream,
            "packed": packed,
        }
        if isinstance(seed, (list, tuple)):
            raise ValueError("Compatibility requires a single integer seed, not a sequence")
        validators.validate_type(seed, int, "seed")
        if isinstance(seed, bool) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer between 0 and 2**32-1")
        for rt_key, rt_val in (
            ("device", device),
            ("dtype", dtype),
            ("device_map", device_map),
        ):
            if isinstance(rt_val, (list, tuple)):
                raise ValueError(
                    f"Compatibility accepts a single {rt_key} configuration, not a sequence"
                )
    else:
        if raw is not _UNSET or native is not _UNSET or packed is not _UNSET:
            raise ValueError(
                "raw, native, and packed coverage flags require preset='compatibility'"
            )
        if stream is not _UNSET:
            if preset == "representative":
                kwargs = dict(kwargs, stream=stream)
            else:
                raise ValueError(
                    "stream requires preset='compatibility' or preset='representative'"
                )
    seeds = _seeds(seed)
    validators.validate_type(timeout, (int, float), "timeout")
    if isinstance(timeout, bool) or not 0 < timeout < float("inf"):
        raise ValueError("timeout must be a finite positive number")
    for name, value in (
        ("resume", resume),
        ("verbose", verbose),
        ("allow_remote_code", allow_remote_code),
        ("save_logs", save_logs),
        ("cache", cache),
    ):
        validators.validate_type(value, bool, name)
    if resume and save is None:
        raise ValueError("resume requires a save directory")
    if model_ids is None:
        model_ids = _representatives() if preset == "representative" else _candidates()
    if isinstance(model_ids, (str, BaseModel, Mapping)):
        model_ids = [model_ids]
    selected = list(model_ids)
    if not selected:
        raise ValueError("model_ids must not be empty")
    for item in selected:
        if isinstance(item, BaseModel):
            raise TypeError(
                "models.benchmark() requires a model ID or reloadable metadata. "
                "Use model.benchmark() for an already-loaded model."
            )
        validators.validate_type(item, (str, Mapping), "model_ids entry")
    names = [
        str(item.get("model_id") or item.get("class") or "custom-model")
        if isinstance(item, Mapping) else item
        for item in selected
    ]
    if len(set(names)) != len(names):
        raise ValueError("model_ids must have unique names")
    loading = {} if load_options is None else dict(load_options)
    if set(loading) - set(names):
        raise ValueError("load_options keys must identify selected models")
    if any(isinstance(config, Mapping) and "env" in config for config in loading.values()):
        raise TypeError("benchmark load_options do not accept env; use the model's environment profile")
    targets = _registered_targets(zip(names, selected))
    if preset == "compatibility":
        for model_name, model_load in loading.items():
            if isinstance(model_load, Mapping):
                group_cfg = model_load.get("model", {})
                for rt_key in ("device", "dtype", "device_map"):
                    for candidate in (
                        model_load.get(rt_key),
                        model_load.get(f"model_{rt_key}"),
                        group_cfg.get(rt_key) if isinstance(group_cfg, Mapping) else None,
                    ):
                        if isinstance(candidate, (list, tuple)):
                            raise ValueError(
                                f"Compatibility accepts a single {rt_key} configuration in load_options[{model_name!r}], not a sequence"
                            )
    common = dict(device=device, dtype=dtype, device_map=device_map)
    for key, value in common.items():
        _choices(value, key)
    jobs = []
    for name, item in zip(names, selected):
        profiles = _profiles(loading.get(name, {}), common)
        if name in targets:
            _transport(item)
            for _, load_kwargs in profiles:
                _transport(load_kwargs)
        for runtime, load_kwargs in profiles:
            for run_seed in seeds:
                identity = {"runtime": runtime, "seed": run_seed}
                job_id = (
                    name
                    if len(profiles) * len(seeds) == 1
                    else f"{name}@{_digest(identity)[:16]}"
                )
                jobs.append((job_id, name, item, runtime, load_kwargs, run_seed))
    options = dict(source=source, preset=preset, save_outputs=save_outputs, **kwargs)
    data_identity = None
    if preset == "compatibility":
        options.update(video_source=video_source, modules=modules)
        _validate_compatibility(
            options.get("iterations"),
            options.get("warmup"),
            seeds[0],
            modules,
            options,
            **compat_flags,
        )
    elif preset == "representative":
        from ._benchmark_performance import validate
        from ._benchmark_data import worker_data

        validate(
            options.get("iterations"),
            options.get("warmup"),
            1 if options.get("batch") is None else options["batch"],
            1 if options.get("workers") is None else options["workers"],
            1 if options.get("prefetch") is None else options["prefetch"],
            (False, True) if options.get("stream") is None else options["stream"],
            options.get("paths"),
            modules,
            video_source,
        )
        source, target, data_identity = worker_data(source, options.get("target"))
        options.update(source=source, target=target)
    elif video_source is not None or modules is not None:
        raise ValueError("video_source and modules require a suite preset")
    # Iterator consumption would give different models different workloads.
    if hasattr(source, "__next__") or getattr(source, "is_stream", False):
        raise ValueError("Multi-model benchmark requires a reusable finite source")
    with files.temp_dir(prefix="klygo-models-benchmark-") as temporary, ExitStack() as cleanup:
        workspace = files.path(temporary)
        root = files.path(save if save is not None else temporary)
        log_path = root / "benchmark.log" if save_logs and save is not None else None
        progress = None
        defer_log = False
        if preset == "compatibility":
            has_checkpoint = files.is_file(root / "checkpoint.json")
            if has_checkpoint and not resume:
                raise FileExistsError("Benchmark checkpoint exists; use resume=True")
            defer_log = has_checkpoint and log_path is not None
            progress = _Progress(
                verbose, max_log_lines, log_interval,
                log_path=None if defer_log else log_path, log_timezone=log_timezone,
                log_color=log_color, timeout=timeout, defer_log=defer_log,
            )
            cleanup.callback(progress.close)
            supplied_media = source is not None and video_source is not None
            started = time.monotonic()
            try:
                source, video_source = _resolve_compatibility_inputs(
                    source, video_source, cache=cache, cache_dir=cache_dir,
                    verbose=verbose, emit=progress.update,
                )
                _images(source)
                _video(video_source)
            except Exception as error:
                progress.update(f"DL ({time.monotonic() - started:.2f}s) Benchmark inputs - {error}")
                raise
            if supplied_media:
                progress.update(f"DL ({time.monotonic() - started:.2f}s) Benchmark inputs - supplied and verified")
            options.update(source=source, video_source=video_source, cache=cache, cache_dir=None)
        manifest = {
            "inference_contract": (
                "raw-forward-native-media-l1-v2"
                if preset == "compatibility"
                else "raw-forward-native-media-v1"
            ),
            "concurrency_contract": "instance-isolated-v1",
            "seed_policy": "apply only in isolated worker processes",
            **(
                {
                    "compatibility_contract": "l1-rnsp-v2",
                    "runtime_policy": "single-runtime-per-model-v1",
                    "compatibility_flags": compat_flags,
                }
                if preset == "compatibility"
                else {}
            ),
            "models": _plain(names, content=True),
            "loading": _plain(loading, content=True),
            "seeds": seeds,
            "specs": {
                name: _plain(dict(item), content=True)
                for name, item in zip(names, selected)
                if isinstance(item, Mapping)
            },
            "jobs": [
                {
                    "id": key,
                    "model_id": name,
                    "runtime": _plain(runtime),
                    "seed": run_seed,
                    "loading": _plain(parameters, content=True),
                }
                for key, name, _, runtime, parameters, run_seed in jobs
            ],
            "options": _plain(options, content=True),
            "data": data_identity,
            "loaded_models": {},
            "allow_remote_code": allow_remote_code,
            "timeout": timeout,
            "environment": _environment(probe_torch=len(targets) < len(names)),
        }
        if targets:
            _transport(options)
            for job in manifest["jobs"]:
                target = targets.get(job["model_id"])
                job["target_environment"] = target.name if target is not None else None
        identities = {}
        unavailable = {}
        for target in targets.values():
            if target.name in identities:
                continue
            try:
                with (
                    files.temp_dir(dir=workspace, prefix="probe-") as probe_dir,
                    _target_snapshot(target, files.path(probe_dir)) as (_, _, identity),
                ):
                    identities[target.name] = identity
            except _TARGET_ERRORS as error:
                unavailable[target.name] = str(error)
                identities[target.name] = {
                    "name": target.name, "python_executable": str(target.python),
                    "unavailable": True,
                }
        if targets:
            manifest["target_environments"] = identities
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
            timeout=timeout,
            progress=progress,
        )
        if defer_log:
            progress.open_log(log_path)
        summary_lines = []
        try:
            total_jobs = len(jobs)
            for job_index, (
                job_id,
                name,
                model_source,
                runtime,
                load_kwargs,
                run_seed,
            ) in enumerate(jobs, 1):
                previous = next(
                    (r for r in store.report["cases"] if r["id"] == job_id), None
                )
                if previous and previous["status"] == "PASS":
                    continue
                folder = root / "models" / _digest(job_id)[:16]
                files.mkdir(folder)
                call_options = dict(
                    options,
                    seed=run_seed,
                    verbose=False,
                    max_log_lines=max_log_lines,
                    log_interval=log_interval,
                )
                if preset is not None:
                    call_options.update(save=folder, resume=resume, verbose=False)
                if preset == "compatibility":
                    call_options.update(compat_flags)
                record = {
                    "id": job_id,
                    "model_id": name,
                    "runtime": _plain(runtime),
                    "seed": run_seed,
                    "status": "RUNNING",
                }
                store.report.update(complete=False, passed=False)
                store.report["cases"] = [
                    r for r in store.report["cases"] if r["id"] != job_id
                ] + [record]
                store.flush()
                store.progress.update(
                    f"[{job_index}/{total_jobs}] LOADING {name} seed={run_seed} {_plain(runtime)}",
                    job_counts=store.report["counts"],
                )

                def job_progress(message):
                    store.progress.update(f"[{job_index}/{total_jobs}] {message}")

                target = targets.get(name)
                with files.temp_dir(dir=workspace, prefix="job-") as job:
                    job_path = files.path(job)
                    placement_path = job_path / PLACEMENT_FILE
                    before = {}
                    device = str(runtime.get("device") or "").lower()
                    sample_gpu = (verbose or log_path is not None) and not device.startswith(("cpu", "mps", "xpu"))
                    try:
                        if target is not None and target.name in unavailable:
                            outcome = {
                                "status": "SKIPPED_ENVIRONMENT",
                                "phase": "startup",
                                "reason": unavailable[target.name],
                            }
                        elif target is not None:
                            with ExitStack() as lease:
                                try:
                                    python, activation, identity = lease.enter_context(
                                        _target_snapshot(target, job_path)
                                    )
                                    if identity != identities[target.name]:
                                        raise ValueError(
                                            f"Environment {target.name!r} changed since benchmark preflight. "
                                            "Use a new run directory to benchmark the updated environment."
                                        )
                                except _TARGET_ERRORS as error:
                                    outcome = {
                                        "status": "SKIPPED_ENVIRONMENT",
                                        "phase": "startup",
                                        "reason": str(error),
                                    }
                                else:
                                    before = _gpu_memory() if sample_gpu else {}
                                    outcome = _run_external(
                                        python, activation, job_path,
                                        {
                                            "id": job_id,
                                            "model_source": _transport(model_source),
                                            "loading": _transport(load_kwargs),
                                            "options": _transport(call_options),
                                            "allow_remote_code": allow_remote_code,
                                            "vram": bool(before),
                                        },
                                        timeout, SimpleNamespace(update=job_progress),
                                    )
                        else:
                            before = _gpu_memory() if sample_gpu else {}
                            outcome = _isolated(
                                model_source,
                                load_kwargs,
                                call_options,
                                allow_remote_code,
                                timeout,
                                SimpleNamespace(update=job_progress),
                                **({"placement_path": str(placement_path)} if before else {}),
                            )
                        record.update(outcome)
                    except BaseException:
                        record["status"] = "INTERRUPTED"
                        raise
                    finally:
                        store.flush()
                        store.progress.update(
                            f"[{job_index}/{total_jobs}] {record['status']} {name} "
                            f"seed={run_seed} {_plain(runtime)} {record.get('reason', '')}",
                            job_counts=store.report["counts"],
                        )
                        if before:
                            for line in _vram_lines(before, placement_path):
                                job_progress(line)
            store.report["complete"] = True
            store.report["passed"] = all(
                r["status"] == "PASS" for r in store.report["cases"]
            )
            store.report["coverage"] = {
                "candidates": len(selected),
                "runs": len(jobs),
                "passed": store.report["counts"].get("PASS", 0),
            }
            store.flush()
            files.save(
                root / "summary.json", store.report, overwrite=True, verbose=False
            )
            counts_str = "  ".join(
                f"{k}={v}" for k, v in store.report.get("counts", {}).items()
            )
            summary_lines = [
                f"SUM Total={len(store.report['cases'])}  {counts_str}".strip()
            ]
            for item in store.report["cases"]:
                dur = f"{float(item.get('seconds') or 0.0):.2f}s"
                status = item.get("status", "FAIL")
                reason = str(item.get("reason") or "").strip()
                if status == "PASS":
                    summary_lines.append(f"PASS {item.get('model_id', '')} ({dur})")
                elif reason:
                    summary_lines.append(
                        f"{status} {item.get('model_id', '')} ({dur}) {reason}"
                    )
                else:
                    summary_lines.append(f"{status} {item.get('model_id', '')} ({dur})")
            for line in summary_lines:
                store.progress.update(line)
            return store.report
        finally:
            try:
                store.progress.publish_summary(summary_lines)
            finally:
                store.close()


benchmark.config = benchmark_config
