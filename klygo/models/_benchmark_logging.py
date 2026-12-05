"""Bounded live notebook/terminal display and worker progress transport."""

from collections import deque
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from html import escape
import math
import sys
import threading
import time

from klygo import validators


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
    """Refresh a single display at a configured interval with bounded history."""

    def __init__(self, enabled, max_log_lines=50, log_interval=1):
        _validate_logging(max_log_lines, log_interval)
        self.enabled = enabled
        self.log_interval = log_interval
        self.lines = deque(maxlen=max_log_lines)
        self.started = time.monotonic()
        self.output = sys.stdout
        self.sink = _sink.get()
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.handle = None
        self.thread = None
        if enabled:
            try:
                from IPython import get_ipython
                from IPython.display import DisplayHandle

                if get_ipython() is not None:
                    self.handle = DisplayHandle()
                    self.handle.display(self._html("Starting benchmark"))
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
    def _html(text):
        from IPython.display import HTML

        return HTML(
            "<pre style='max-height:34em;overflow:auto'>" + escape(text) + "</pre>"
        )

    def _heartbeat(self):
        while not self.stop.wait(self.log_interval):
            self._render()

    def update(self, message):
        # Worker stores emit events even when their own display is disabled.
        message = str(message).replace("\r", " ")
        if self.sink is not None:
            self.sink(message[:2048])
        if not self.enabled:
            return
        with self.lock:
            first_update = not self.lines
            self.lines.extend(
                line[:2048] for line in message.splitlines() if line.strip()
            )
            if first_update and self.lines:
                self._render()

    def _render(self):
        with self.lock:
            elapsed = time.monotonic() - self.started
            if self.handle is not None:
                text = f"Benchmark elapsed: {elapsed:.0f}s\n" + "\n".join(self.lines)
                self.handle.update(self._html(text))
            else:
                last = self.lines[-1] if self.lines else "Starting benchmark"
                text = f"[{elapsed:.0f}s] {last}"[:180]
                self.output.write("\r" + text.ljust(180))
                self.output.flush()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.enabled:
            self._render()
            if self.handle is None:
                self.output.write("\n")
                self.output.flush()


class _LogStream:
    """Coalesce backend writes; never retain unbounded text or save console logs."""

    def __init__(self, progress):
        self.progress = progress
        self.pending = ""
        self.encoding = "utf-8"

    def write(self, text):
        # Split before accumulation so large or newline-free writes stay bounded.
        for offset in range(0, len(text), 2048):
            pieces = (
                (self.pending + text[offset : offset + 2048])
                .replace("\r", "\n")
                .split("\n")
            )
            for line in pieces[:-1]:
                if line.strip():
                    self.progress.update(line)
            self.pending = pieces[-1]
            if len(self.pending) >= 2048:
                self.progress.update(self.pending[:2048])
                self.pending = self.pending[2048:]
        return len(text)

    def flush(self):
        if self.pending.strip():
            self.progress.update(self.pending)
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
