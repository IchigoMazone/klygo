"""Bounded live notebook/terminal display and worker progress transport."""

from collections import deque
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from html import escape
import math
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
    """Refresh a single display at a configured interval with bounded history."""

    def __init__(self, enabled, max_log_lines=25, log_interval=1, log_path=None):
        _validate_logging(max_log_lines, log_interval)
        self.enabled = enabled
        self.log_interval = log_interval
        self.lines = deque(maxlen=max_log_lines)
        self.started = time.monotonic()
        self.current_task = "Starting benchmark"
        self.task_started = self.started
        self._next_slow_warn = 60
        self.output = sys.stdout
        self.sink = _sink.get()
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.handle = None
        self.thread = None
        self._log_file = None
        if log_path is not None:
            resolved = files.path(log_path)
            files.mkdir(files.parent(resolved))
            self._log_file = open(resolved, "a", encoding="utf-8")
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
    def _html(text, *, header=None):
        from IPython.display import HTML

        if header is None:
            return HTML(
                "<pre style='max-height:34em;overflow:auto'>" + escape(text) + "</pre>"
            )
        return HTML(
            "<div style='font-family:monospace;font-size:12px'>"
            f"<div style='font-weight:600;margin-bottom:4px'>{escape(header)}</div>"
            "<div style='max-height:30em;overflow:auto;display:flex;flex-direction:column-reverse'>"
            f"<pre style='margin:0;white-space:pre-wrap'>{escape(text)}</pre>"
            "</div></div>"
        )

    def _heartbeat(self):
        while not self.stop.wait(self.log_interval):
            with self.lock:
                if (self.enabled or self._log_file is not None) and self.lines:
                    step_elapsed = time.monotonic() - self.task_started
                    if step_elapsed >= self._next_slow_warn:
                        stamp = time.strftime("%H:%M:%S")
                        entry = f"[{stamp}] [SLOW] {self.current_task} still running ({self._next_slow_warn}s)"[
                            :2048
                        ]
                        self.lines.append(entry)
                        if self._log_file is not None:
                            self._log_file.write(entry + "\n")
                            self._log_file.flush()
                        self._next_slow_warn += 60
            self._render()

    def update(self, message):
        # Worker stores emit events even when their own display is disabled.
        message = str(message)
        if self.sink is not None:
            self.sink(message.replace("\r", " ")[:2048])
        if not self.enabled and self._log_file is None:
            return
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            first_update = not self.lines
            for raw_line in message.replace("\r\n", "\n").splitlines():
                line = raw_line.rsplit("\r", 1)[-1].strip()
                if line:
                    entry = f"[{stamp}] {line}"[:2048]
                    self.lines.append(entry)
                    if self._log_file is not None:
                        self._log_file.write(entry + "\n")
                        self._log_file.flush()
                    if line != self.current_task:
                        self.current_task = line[:160]
                        self.task_started = time.monotonic()
                        self._next_slow_warn = 60
            if self.enabled and first_update and self.lines:
                self._render()

    def _render(self):
        with self.lock:
            elapsed = time.monotonic() - self.started
            step_elapsed = time.monotonic() - self.task_started
            if self.handle is not None:
                header = (
                    f"Benchmark elapsed: {elapsed:.0f}s | "
                    f"Step ({step_elapsed:.0f}s): {self.current_task}"
                )
                body = "\n".join(self.lines)
                self.handle.update(self._html(body, header=header))
            else:
                last = self.lines[-1] if self.lines else "Starting benchmark"
                text = f"[{elapsed:.0f}s | {step_elapsed:.0f}s] {last}"[:180]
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
