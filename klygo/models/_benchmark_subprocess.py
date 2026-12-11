"""Run one benchmark job under a registered environment's interpreter."""

from collections.abc import Mapping
import math
import os
import signal
import subprocess
import sys
import threading
import time

import klygo
from klygo import files
from klygo.environments._fingerprint import actual_fingerprint
from klygo.environments._security import redact_text
from ._benchmark_logging import _ALL_OUTCOMES

_PROTOCOL = 1
_WORKER = "klygo.models._benchmark_worker"


def _transport(value):
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, os.PathLike):
        return str(files.path(value).absolute())
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {key: _transport(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_transport(item) for item in value]
    raise TypeError(
        f"External benchmark requires JSON-compatible options and inputs or paths, "
        f"got {type(value).__name__}. Pass filesystem paths for external benchmark inputs."
    )


def _stop_process(process):
    if sys.platform != "win32":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()
    if sys.platform != "win32":
        # The leader can exit before a descendant releases the inherited pipes.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _launch(python, activation, arguments, timeout, emit):
    def drain(pipe, stream):
        # TextIOWrapper decodes incrementally and normalizes CR/LF boundaries.
        try:
            with pipe:
                while text := pipe.readline(2048):
                    emit(stream, text.rstrip("\n"))
        except OSError as error:
            emit("stderr", f"Could not read worker {stream}: {error}")

    process = subprocess.Popen(
        [str(python), "-I", "-u", "-X", "utf8", "-m", _WORKER, *arguments],
        env=activation,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=sys.platform != "win32",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
    )
    readers = []
    try:
        for stream in ("stdout", "stderr"):
            reader = threading.Thread(
                target=drain, args=(getattr(process, stream), stream), daemon=True
            )
            reader.start()
            readers.append(reader)
        return process.wait(timeout=timeout)
    except BaseException:
        _stop_process(process)
        raise
    finally:
        for reader in readers:
            reader.join(timeout=1)
        if any(reader.is_alive() for reader in readers):
            _stop_process(process)
            for reader in readers:
                reader.join(timeout=2)
        for stream in ("stdout", "stderr")[len(readers):]:
            getattr(process, stream).close()


def _probe(env, activation, folder):
    if not files.is_file(env.python):
        raise ValueError(f"Python executable for environment {env.name!r} is missing: {env.python}")
    path = folder / "environment.json"
    diagnostics = []

    def diagnose(stream, text):
        if stream == "stderr":
            diagnostics.append(redact_text(text))
            del diagnostics[:-4]

    try:
        code = _launch(env.python, activation, ["--probe", str(path)], 30, diagnose)
        if code or not files.is_file(path):
            raise ValueError(f"worker probe exited with code {code}: {' '.join(diagnostics)}")
        identity = files.load(path, verbose=False)
        if identity["protocol"] != _PROTOCOL or identity["klygo_version"] != klygo.__version__:
            raise ValueError(f"expected worker protocol {_PROTOCOL} and Klygo {klygo.__version__}")
        if identity["python_executable"] != str(env.python):
            actual = os.path.normcase(os.path.abspath(identity["python_executable"]))
            if actual != os.path.normcase(os.path.abspath(env.python)):
                raise ValueError(f"worker reported an unexpected interpreter: {actual}")
        return {
            **identity,
            "name": env.name,
            "type": env.type,
            "backend": env.backend,
            "fingerprint": actual_fingerprint(
                python_executable=identity["python_executable"],
                python_version=identity["python"],
                packages=identity["versions"],
            ),
            "runtime_visibility": {
                key: activation[key]
                for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "KERAS_BACKEND")
                if key in activation
            },
        }
    except (KeyError, TypeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(
            f"Cannot run Klygo in environment {env.name!r} ({env.python}): {error}. "
            f"Install a compatible Klygo build in that environment and retry."
        ) from error


def _run_external(python, activation, folder, request, timeout, progress):
    request_path = folder / "request.json"
    result_path = folder / "result.json"
    checkpoint = request.get("options", {}).get("save")
    started = time.monotonic()
    stage = "startup"
    stderr_tail = ""
    lock = threading.Lock()

    def emit(stream, text):
        nonlocal stage, stderr_tail
        if not text.strip():
            return
        text = redact_text(text)
        with lock:
            if stream == "stderr":
                stderr_tail = text
            elif text.startswith("LOADING "):
                stage = "load"
            elif text.startswith(("LOADED ", "RUNNING ", "PROGRESS ")):
                stage = "benchmark"
            progress.update(f"STDERR {text}" if stream == "stderr" else text)

    def failure(status, reason):
        return {
            "status": status, "phase": stage, "reason": reason,
            "seconds": time.monotonic() - started,
        }

    try:
        files.save(request_path, {"protocol": _PROTOCOL, **request}, verbose=False)
    except (OSError, TypeError, ValueError) as error:
        return failure("FAIL", f"Cannot save benchmark worker request: {error}")
    try:
        code = _launch(
            python, activation, [str(request_path), str(result_path)], timeout, emit
        )
    except subprocess.TimeoutExpired:
        return failure("TIMEOUT", f"Model job exceeded {timeout} seconds during {stage}")
    except OSError as error:
        return failure("FAIL", f"Cannot launch benchmark worker: {error}")
    if code:
        detail = f": {stderr_tail}" if stderr_tail else ""
        status = "OOM" if "out of memory" in stderr_tail.lower() else "FAIL"
        return failure(status, f"Benchmark worker exited with code {code}{detail}")
    try:
        result = files.load(result_path, verbose=False)
        outcome = result["outcome"]
        if (
            result["protocol"] != _PROTOCOL
            or result["id"] != request["id"]
            or outcome["status"] not in _ALL_OUTCOMES
            or outcome["status"] == "PASS" and not isinstance(outcome.get("report"), dict)
        ):
            raise ValueError("unexpected result identity or schema")
        return outcome
    except (KeyError, OSError, ValueError, TypeError) as error:
        where = f" Check partial artifacts in {checkpoint}." if checkpoint else ""
        return failure("FAIL", f"Invalid or missing benchmark worker result: {error}.{where}")
