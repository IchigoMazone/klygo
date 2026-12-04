"""Sequential orchestration of the single-model benchmark API."""

from contextlib import redirect_stderr, redirect_stdout
import gc
import logging
from logging.handlers import RotatingFileHandler
import multiprocessing
import sys
import tempfile
import time

from klygo import files, validators
from .base import BaseModel
from ._benchmark import (
    _LogStream, _Store, _digest, _environment, _plain, _seeded,
    _validate_compatibility, _weights,
)

__all__ = ["benchmark"]


def _candidates():
    from .load import _get_registry

    result = []
    for name, entry in _get_registry().items():
        if "option" not in entry:
            result.append(name)
        else:
            for option in entry["option"]:
                result.append(option if option.endswith(".pt") else name.replace("*", option))
    return result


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


def _run(model_source, loading, options, allow_remote_code):
    """Load once and delegate once; all prediction checks belong to the instance."""
    from klygo import models

    model = None
    phase = "load"
    locate = False
    started = time.perf_counter()
    try:
        from .load import _resolve

        metadata = (model_source._metadata if isinstance(model_source, BaseModel)
                    else files.load(model_source, verbose=False)
                    if files.is_file(model_source) and files.extension(model_source) == ".json"
                    else _resolve(model_source) or {})
        locate = "LocateAnything" in str(metadata.get("class", ""))
        remote = (locate or loading.get("model_trust_remote_code")
                  or loading.get("model", {}).get("trust_remote_code")
                  or metadata.get("model", {}).get("trust_remote_code"))
        if remote and not allow_remote_code:
            return {"status": "SKIPPED_POLICY", "reason": "Remote model code requires allow_remote_code=True"}
        if locate and allow_remote_code:
            loading = {**loading, "model_trust_remote_code": True}
        with _seeded(options.get("seed", 42)):
            model = models.load(model_source, **loading)
        phase = "benchmark"
        call_options = dict(options)
        report = model.benchmark(**call_options)
        return {"status": "PASS" if report.get("passed", True) else "FAIL", "report": report,
                "seconds": time.perf_counter() - started}
    except Exception as error:
        status = _status(error)
        if phase == "load" and locate and isinstance(error, RuntimeError) and (
            "requires CUDA-enabled PyTorch" in str(error)
        ):
            status = "SKIPPED_ENVIRONMENT"
        if phase == "load" and locate and isinstance(error, ValueError) and (
            "lacks bfloat16 support" in str(error)
        ):
            status = "UNSUPPORTED"
        if phase != "load" and status in {"SKIPPED_ENVIRONMENT", "SKIPPED_NOT_FOUND"}:
            status = "FAIL"
        return {"status": status, "phase": phase, "error_type": type(error).__name__,
                "reason": str(error), "seconds": time.perf_counter() - started}
    finally:
        model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _worker(connection, model_source, loading, options, allow_remote_code, log_path):
    logger = logging.getLogger("klygo.benchmark.worker")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=4,
                                  encoding="utf-8")
    logger.addHandler(handler)
    try:
        with redirect_stdout(_LogStream(logger)), redirect_stderr(_LogStream(logger)):
            connection.send(_run(model_source, loading, options, allow_remote_code))
    finally:
        connection.close()
        handler.close()
        logger.removeHandler(handler)


def _isolated(model_source, loading, options, allow_remote_code, timeout, log_path, progress):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, model_source, loading, options,
                                                   allow_remote_code, str(log_path)))
    started = time.monotonic()
    process.start()
    sender.close()
    try:
        while True:
            if receiver.poll(min(1, max(.01, timeout - (time.monotonic() - started)))):
                try:
                    return receiver.recv()
                except EOFError:
                    return {"status": "FAIL", "reason": "Benchmark worker exited without a result"}
            if time.monotonic() - started >= timeout:
                return {"status": "TIMEOUT", "reason": f"Model job exceeded {timeout} seconds"}
            if not process.is_alive():
                return {"status": "FAIL", "reason": f"Benchmark worker exited with code {process.exitcode}"}
            progress.update(f"{str(model_source)[:55]:55} running {time.monotonic() - started:.0f}s")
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
    preset="compatibility",
    video_source=None,
    modules=None,
    seed=42,
    save=None,
    resume=False,
    load_options=None,
    allow_remote_code=False,
    timeout=600,
    verbose=True,
    **kwargs,
):
    """Load models sequentially and call each model's benchmark exactly once.

    Parameters
    ----------
    model_ids : sequence of str or BaseModel, optional
        Concrete load names or already-loaded wrappers. None selects all concrete
        registry candidates. Strings run in fresh spawned processes; loaded
        wrappers run in the caller and cannot have a hard deadline.
    source : object, optional
        Finite images forwarded to the instance API.
    preset : {"compatibility", None}, default="compatibility"
        Instance benchmark preset. None selects existing latency measurement.
    video_source : path-like, optional
        Exactly 32 video frames for compatibility.
    modules : sequence of str, optional
        Compatibility modules forwarded unchanged.
    seed : int, default=42
        One seed for model loading and compatibility execution.
    save : path-like, optional
        Run directory containing aggregate and per-model checkpoints and logs.
    resume : bool, default=False
        Resume matching checkpoints; successful jobs are reused.
    load_options : mapping, optional
        Per-load-name keyword mappings passed only to models.load.
    allow_remote_code : bool, default=False
        Explicitly opt into the pinned Locate Anything remote implementation.
    timeout : float, default=600
        Hard deadline in seconds per string model job, including loading.
    verbose : bool, default=True
        Print a rolling progress line; worker logs rotate on disk.
    **kwargs : object
        Instance benchmark arguments, including iterations, warmup, and prompt.

    Returns
    -------
    dict
        Manifest, one outcome per model, counts, and coverage. Missing models,
        optional dependencies, failures, OOM and timeouts remain visible.

    Raises
    ------
    ValueError
        Invalid arguments, preset, or incompatible resume manifest.
    FileExistsError
        A checkpoint exists without resume=True.

    Notes
    -----
    This function contains no prediction or measurement implementation. In a
    Python script, call it under an if __name__ == "__main__" guard. Level 2/3
    application presets are reserved for future implementation.
    """
    if preset not in (None, "compatibility"):
        raise ValueError("Supported presets are None and 'compatibility'")
    validators.validate_type(timeout, (int, float), "timeout")
    if isinstance(timeout, bool) or not 0 < timeout < float("inf"):
        raise ValueError("timeout must be a finite positive number")
    for name, value in (("resume", resume), ("verbose", verbose), ("allow_remote_code", allow_remote_code)):
        validators.validate_type(value, bool, name)
    if resume and save is None:
        raise ValueError("resume requires a save directory")
    if model_ids is None:
        model_ids = _candidates()
    if isinstance(model_ids, (str, BaseModel)):
        model_ids = [model_ids]
    selected = list(model_ids)
    if not selected:
        raise ValueError("model_ids must not be empty")
    for item in selected:
        validators.validate_type(item, (str, BaseModel), "model_ids entry")
    names = [item.model_id if isinstance(item, BaseModel) else item for item in selected]
    if len(set(names)) != len(names):
        raise ValueError("model_ids must have unique names")
    loading = {} if load_options is None else dict(load_options)
    if set(loading) - set(names):
        raise ValueError("load_options keys must identify selected models")
    for name, item in zip(names, selected):
        if isinstance(item, BaseModel) and loading.get(name):
            raise ValueError("load_options cannot reconfigure an already-loaded model")
    options = dict(source=source, preset=preset, **kwargs)
    if preset is not None:
        options.update(video_source=video_source, modules=modules, seed=seed)
        _validate_compatibility(options.get("iterations"), options.get("warmup"), seed, modules, options)
    elif video_source is not None or modules is not None:
        raise ValueError("video_source and modules require compatibility")
    # Iterator consumption would give different models different workloads.
    if hasattr(source, "__next__") or getattr(source, "is_stream", False):
        raise ValueError("Multi-model benchmark requires a reusable finite source")
    manifest = {"models": _plain(names, content=True), "loading": _plain(loading, content=True),
                "options": _plain(options, content=True),
                "loaded_models": {name: {"metadata": _plain(item._metadata.to_dict(), content=True),
                                         "settings": _plain(getattr(item, "predict_config", {})),
                                         "weights": _weights(item)}
                                  for name, item in zip(names, selected) if isinstance(item, BaseModel)},
                "allow_remote_code": allow_remote_code, "timeout": timeout,
                "environment": _environment()}
    with tempfile.TemporaryDirectory(prefix="klygo-models-benchmark-") as temporary:
        root = files.path(save if save is not None else temporary)
        store = _Store(root, manifest, resume, verbose)
        try:
            for name, model_source in zip(names, selected):
                previous = next((r for r in store.report["cases"] if r["id"] == name), None)
                if previous and previous["status"] == "PASS":
                    continue
                folder = root / "models" / _digest(name)[:16]
                files.mkdir(folder)
                call_options = dict(options)
                if preset is not None:
                    call_options.update(save=folder, resume=resume, verbose=False)
                load_kwargs = dict(loading.get(name, {}))
                if name in ("locate-anything", "nvidia/LocateAnything-3B") and allow_remote_code:
                    load_kwargs["model_trust_remote_code"] = True
                record = {"id": name, "status": "RUNNING"}
                store.report.update(complete=False, passed=False)
                store.report["cases"] = [r for r in store.report["cases"] if r["id"] != name] + [record]
                store.flush()
                try:
                    if isinstance(model_source, BaseModel):
                        outcome = _run(model_source, load_kwargs, call_options, allow_remote_code)
                    else:
                        outcome = _isolated(model_source, load_kwargs, call_options, allow_remote_code,
                                            timeout, folder / "worker.log", store.progress)
                    record.update(outcome)
                except BaseException:
                    record["status"] = "INTERRUPTED"
                    raise
                finally:
                    store.flush()
                store.logger.info("%s %s", record["status"], name)
                store.progress.update(f"{name[:55]:55} {record['status']:24}")
            store.report["complete"] = True
            store.report["passed"] = all(r["status"] == "PASS" for r in store.report["cases"])
            store.report["coverage"] = {"candidates": len(selected),
                                        "passed": store.report["counts"].get("PASS", 0)}
            store.flush()
            files.save(root / "summary.json", store.report, overwrite=True, verbose=False)
            return store.report
        finally:
            store.close()
