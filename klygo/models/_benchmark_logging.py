"""Bounded live notebook/terminal display and worker progress transport."""

from collections import deque
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
import math
import re
import sys
import threading
import time

from klygo import files, validators


def _validate_logging(max_log_lines, log_interval):
    validators.validate_count(max_log_lines, "max_log_lines")
    validators.validate_type(log_interval, (int, float), "log_interval")
    if (
        isinstance(log_interval, bool)
        or not math.isfinite(log_interval)
        or log_interval <= 0
    ):
        raise ValueError("log_interval must be a finite positive number of seconds")


_sink = ContextVar("benchmark_progress_sink", default=None)


@contextmanager
def _event_sink(callback):
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


class _Progress:
    """Plain aligned status lines with bounded history and optional file logging."""

    def __init__(self, enabled, max_log_lines=25, log_interval=1, log_path=None):
        _validate_logging(max_log_lines, log_interval)
        self.enabled, self.log_interval = enabled, log_interval
        self.lines = deque(maxlen=max_log_lines)
        self.started = time.monotonic()
        self.current_task = "Starting benchmark"
        self.task_started = self.started
        self._next_slow_warn = 60
        self.output, self.sink = sys.stdout, _sink.get()
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.handle = self.thread = self._log_file = None
        self._rendered = None
        self._last_render = -float("inf")
        if log_path is not None:
            resolved = files.path(log_path)
            files.mkdir(files.parent(resolved))
            self._log_file = open(resolved, "a", encoding="utf-8")
        if enabled:
            try:
                from IPython import get_ipython
                from IPython.display import DisplayHandle, Pretty

                if get_ipython() is not None:
                    self.handle = DisplayHandle()
                    self.handle.display(Pretty(""))
            except ImportError:
                pass
            self.thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type is not None:
            self.update(f"{error_type.__name__}: {error}")
        self.close()

    @staticmethod
    def _aligned(line):
        counter = re.match(r"^\[(\d+)/(\d+)\]\s*", line)
        prefix = ""
        if counter:
            prefix = f"[{int(counter[1]):3}/{int(counter[2]):3}]  "
            line = line[counter.end() :]
        parts = line.split(maxsplit=2)
        status = parts[0] if parts else "INFO"
        if status in {
            "RUNNING",
            "LOADING",
            "PASS",
            "FAIL",
            "SKIP",
            "UNSUPPORTED",
            "EXPECTED_ERROR",
            "OOM",
            "TIMEOUT",
            "INTERRUPTED",
            "COMPLETED",
        }:
            subject = parts[1] if len(parts) > 1 else ""
            rest = parts[2] if len(parts) > 2 else ""
            return f"{prefix}{subject:<40}  {status:<16}  {rest}".rstrip()
        return prefix + line

    def _heartbeat(self):
        while not self.stop.wait(self.log_interval):
            self._render()

    def update(self, message):
        # File logs and IPC contain plain text only, even for colored backend logs.
        message = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(message))
        if self.sink is not None:
            self.sink(message.replace("\r", " ")[:2048])
        if not self.enabled and self._log_file is None:
            return
        with self.lock:
            first = not self.lines
            for raw in message.replace("\r\n", "\n").splitlines():
                line = raw.rsplit("\r", 1)[-1].strip()
                if not line:
                    continue
                entry = f"[{time.strftime('%H:%M:%S')}] {self._aligned(line)}"[:2048]
                if self.lines and self.lines[-1] == entry:
                    continue
                self.lines.append(entry)
                self.current_task = line[:160]
                self.task_started = time.monotonic()
                if self._log_file is not None:
                    self._log_file.write(entry + "\n")
                    self._log_file.flush()
            if self.enabled and first:
                self._render()

    def _render(self):
        with self.lock:
            if not self.enabled or not self.lines:
                return
            current = "\n".join(self.lines)
            if current == self._rendered:
                return
            self._rendered = current
            if self.handle is not None:
                from IPython.display import Pretty

                self.handle.update(Pretty(current))
            else:
                last = self.lines[-1]
                if getattr(self.output, "isatty", lambda: False)():
                    color = (
                        "\x1b[31m"
                        if "FAIL" in last
                        else (
                            "\x1b[32m"
                            if "PASS" in last or "COMPLETED" in last
                            else "\x1b[33m"
                        )
                    )
                    self.output.write("\r" + color + last[:200].ljust(200) + "\x1b[0m")
                else:
                    self.output.write(last + "\n")
                self.output.flush()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        self._render()
        if (
            self.enabled
            and self.handle is None
            and getattr(self.output, "isatty", lambda: False)()
        ):
            self.output.write("\n")
            self.output.flush()
        with self.lock:
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None


class _LogStream:
    """Coalesce backend writes; never retain unbounded text or save console logs."""

    def __init__(self, progress):
        # Avoid exposing `.progress` on sys.stdout/stderr; Ultralytics TQDM calls it if present.
        self._progress = progress
        self.pending = ""
        self.encoding = "utf-8"

    def write(self, text):
        # Coalesce carriage-return redraws and split before accumulation so logs stay bounded.
        text = text.replace("\r\n", "\n")
        for offset in range(0, len(text), 2048):
            chunk = text[offset : offset + 2048]
            pieces = (self.pending + chunk).split("\n")
            for line in pieces[:-1]:
                cleaned = line.rsplit("\r", 1)[-1]
                if cleaned.strip():
                    self._progress.update(cleaned)
            self.pending = pieces[-1].rsplit("\r", 1)[-1]
            if len(self.pending) >= 2048:
                self._progress.update(self.pending[:2048])
                self.pending = self.pending[2048:]
        return len(text)

    def flush(self):
        if self.pending.strip():
            self._progress.update(self.pending)
        self.pending = ""

    def isatty(self):
        return False


@contextmanager
def _capture(progress):
    stream = _LogStream(progress)
    try:
        with redirect_stdout(stream), redirect_stderr(stream):
            yield
    finally:
        stream.flush()
