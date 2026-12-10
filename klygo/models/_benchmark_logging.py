"""Bounded live notebook/terminal display and worker progress transport."""

import ast
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone, tzinfo
import math
import re
import sys
import threading
import time

from klygo import files, validators

_CAPTURE_TARGET = ContextVar("klygo_capture_target", default=None)
_CAPTURE_LOCK = threading.Lock()
_CAPTURE_USERS = 0
_CAPTURE_ROUTERS = None


class _StreamRouter:
    """Route only the current context's writes; unrelated threads keep stdout."""

    def __init__(self, fallback):
        self.fallback = fallback

    def write(self, text):
        target = _CAPTURE_TARGET.get()
        return (self.fallback if target is None else target).write(text)

    def flush(self):
        target = _CAPTURE_TARGET.get()
        return (self.fallback if target is None else target).flush()

    def __getattr__(self, name):
        return getattr(self.fallback, name)


def _console_output(stream):
    # Progress rendering must not feed its own captured output back into itself.
    while isinstance(stream, _StreamRouter):
        stream = stream.fallback
    return stream


def _resolve_timezone(log_timezone=None):
    """Resolve None (local system time), an hour offset, or tzinfo into a tzinfo."""
    if log_timezone is None:
        return None
    if isinstance(log_timezone, tzinfo):
        return log_timezone
    if isinstance(log_timezone, bool) or not isinstance(log_timezone, (int, float)):
        raise TypeError("log_timezone must be a numeric UTC hour offset or tzinfo")
    if not math.isfinite(log_timezone) or not -24 <= log_timezone <= 24:
        raise ValueError("log_timezone offset must be between -24 and 24 hours")
    return timezone(timedelta(hours=float(log_timezone)))


def _validate_logging(max_log_lines, log_interval, log_timezone=None, log_color=False):
    validators.validate_count(max_log_lines, "max_log_lines")
    validators.validate_type(log_interval, (int, float), "log_interval")
    if (
        isinstance(log_interval, bool)
        or not math.isfinite(log_interval)
        or log_interval <= 0
    ):
        raise ValueError("log_interval must be a finite positive number of seconds")
    _resolve_timezone(log_timezone)
    validators.validate_type(log_color, bool, "log_color")


_sink = ContextVar("benchmark_progress_sink", default=None)

_NOISY_PREFIXES = (
    "Creating new Ultralytics Settings",
    "View Ultralytics Settings",
    "Update Settings with",
)

_CASE_DESCRIPTIONS = {
    "loading/info": "verify model metadata, schema flags, and info() contract",
    "modes/raw_model_stream_off": "verify raw mode with backend model_stream=False",
    "modes/raw_model_stream_on": "verify raw mode with backend model_stream=True",
    "modes/native_model_stream_rejected": "verify non-raw mode rejects model_stream=True",
    "modes/raw_execution_locks": "verify raw mode rejects Klygo execution controls",
    "batching/incomplete_final_batch": "verify batching handles incomplete final batch",
    "outputs/images_16": "predict image batch into standard Detections frames",
    "outputs/video_32": "stream video frames into ordered Detections frames",
    "outputs/packed_parity": "compare packed=True vs materialized Detections parity",
    "outputs/empty_input": "return empty Detections without error on empty input",
    "sources/pil": "predict directly from a single PIL Image input",
    "sources/numpy": "predict directly from a NumPy RGB array input",
    "sources/path": "load and predict from an image file path",
    "sources/directory": "load and predict from an image directory",
    "sources/indexed": "predict from an indexed MediaFrames collection",
    "sources/lazy_stream": "predict from a lazy streaming MediaFrames collection",
    "batching/batch_2": "verify batched inference with batch=2",
    "scheduling/workers_2": "verify parallel decode with workers=2",
    "scheduling/prefetch_2": "verify background prefetch with prefetch=2",
    "sampling/stride_2": "verify video frame sampling with stride=2",
    "sampling/max_frames_5": "verify video truncation cap with max_frames=5",
    "prompts/baseline": "predict with the default/baseline prompt",
    "prompts/reuse": "reuse previously bound prompt without re-specifying",
    "prompts/clear": "verify prompt='' clears or rejects empty prompt cleanly",
    "prompts/vocabulary_transitions": "switch prompts across calls without vocabulary leakage",
    "preprocessing/resize_trace": "restore bounding boxes from traced preprocessing resize",
    "state/latency_isolation": "ensure detector.benchmark() preserves predict state",
    "state/locked_group": "reject prediction on a locked Detections group",
    "cleanup/early_stream_close": "release resources cleanly when closing a stream early",
    "device_map/auto": "place and run model across devices with device_map='auto'",
}

_STATUS_SHORT = {
    "EXPECTED_ERROR": "EXP",
    "UNSUPPORTED": "UNSUP",
    "SKIPPED_ENVIRONMENT": "SKIP",
    "SKIPPED_NOT_FOUND": "SKIP",
    "SKIPPED_POLICY": "SKIP",
    "TIMEOUT": "TIME",
    "INTERRUPTED": "INT",
}

_ALL_OUTCOMES = {
    "PASS",
    "FAIL",
    "SKIP",
    "UNSUPPORTED",
    "EXPECTED_ERROR",
    "SKIPPED_ENVIRONMENT",
    "SKIPPED_NOT_FOUND",
    "SKIPPED_POLICY",
    "OOM",
    "TIMEOUT",
    "INTERRUPTED",
}


_TAG_ANSI = {
    "DONE": "\x1b[1;35m",
    "COMP": "\x1b[1;35m",
    "SUM": "\x1b[1;35m",
    "FAIL": "\x1b[1;31m",
    "OOM": "\x1b[1;31m",
    "TIME": "\x1b[1;31m",
    "INT": "\x1b[1;31m",
    "WARN": "\x1b[1;38;5;166m",
}


def _colorize_line(line):
    match = re.match(r"^(\[\d{2}:\d{2}:\d{2}\])\s+([A-Z]+)(\s+.*)$", line)
    if not match:
        return line
    stamp, tag, rest = match[1], match[2], match[3]
    code = _TAG_ANSI.get(tag)
    if not code:
        return line
    return f"{code}{line}\x1b[0m"


def _describe_case(subject):
    if subject in _CASE_DESCRIPTIONS:
        return _CASE_DESCRIPTIONS[subject]
    if re.match(r"^modes/r[01]n[01]s[01]p[01]$", subject):
        return (
            f"run mode raw={subject[7]}, native={subject[9]}, stream={subject[11]}, packed={subject[13]}"
        )
    if re.match(r"^modes/n[01]s[01]p[01]$", subject):
        return (
            f"run mode native={subject[7]}, stream={subject[9]}, packed={subject[11]}"
        )
    return ""


@contextmanager
def _event_sink(callback):
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


class _Progress:
    """Plain aligned status lines with bounded history and optional file logging."""

    def __init__(
        self,
        enabled,
        max_log_lines=25,
        log_interval=1,
        log_path=None,
        log_timezone=None,
        log_color=False,
        timeout=600,
    ):
        _validate_logging(max_log_lines, log_interval, log_timezone, log_color)
        self.enabled, self.log_interval, self.log_color = (
            enabled,
            log_interval,
            log_color,
        )
        self.time_width = max(5, len(f"{float(timeout):.2f}s"))
        self.tz = _resolve_timezone(log_timezone)
        self.lines = deque(maxlen=max_log_lines)
        self.started = time.monotonic()
        self.current_job = ""
        self.current_step = "Starting benchmark"
        self.current_case = ""
        self.step_started = self.started
        self.job_counts = {"PASS": 0, "FAIL": 0}
        self._active_bar = None
        self._bar_started = self.started
        self._pending_file_bar = None
        self._next_slow_warn = 60
        self.output, self.sink = _console_output(sys.stdout), _sink.get()
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.handle = self.thread = self._log_file = None
        self._rendered = None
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

    def _stamp(self):
        return datetime.now(self.tz).strftime("%H:%M:%S")

    @staticmethod
    def _format_duration(seconds):
        total = max(0, int(seconds))
        mins, secs = divmod(total, 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours:02d}h{mins:02d}m{secs:02d}s"
        return f"{mins:02d}m{secs:02d}s"

    @staticmethod
    def _is_download_bar(line):
        if line.startswith(("Fetching ", "Loading checkpoint shards:")):
            return True
        if line.startswith("Downloading ") and (
            "%" in line or "it/s" in line or "B/s" in line
        ):
            return True
        return bool(re.search(r"\d+%[|\s\u2500-\u259f]", line))

    def _flush_pending_bar(self):
        if self._pending_file_bar is not None and self._log_file is not None:
            self._log_file.write(self._pending_file_bar + "\n")
            self._log_file.flush()
        self._pending_file_bar = None
        self._active_bar = None

    def _track_state(self, line):
        counter = re.match(r"^\[(\d+)/(\d+)\]\s*(.+)$", line)
        if counter:
            idx, total, rest = int(counter[1]), int(counter[2]), counter[3]
            if rest.startswith("LOADING "):
                body = rest[len("LOADING ") :].strip()
                m = re.match(r"^(\S+)\s+seed=(\S+)\s+(\{.*\})$", body)
                if m:
                    model_name, seed_val = m[1], m[2]
                    try:
                        rt = ast.literal_eval(m[3])
                        dev_part = (
                            f"device_map={rt['device_map']!r}"
                            if rt.get("device") is None
                            and rt.get("device_map") is not None
                            else f"device={rt.get('device')!r}"
                        )
                        dt_part = f"dtype={rt.get('dtype')!r}"
                        self.current_job = f"JOB {idx}/{total}: {model_name} ({dev_part}, {dt_part}, seed={seed_val})"
                    except (SyntaxError, ValueError):
                        self.current_job = f"JOB {idx}/{total}: {model_name}"
                self.current_case = ""
                self.current_step = "LOADING"
                self.step_started = time.monotonic()
                return
            status = rest.split(maxsplit=1)[0]
            if status in _ALL_OUTCOMES:
                if status == "PASS":
                    self.job_counts["PASS"] = self.job_counts.get("PASS", 0) + 1
                elif status in {"FAIL", "OOM", "TIMEOUT", "INTERRUPTED"}:
                    self.job_counts["FAIL"] = self.job_counts.get("FAIL", 0) + 1
                self.current_case = ""
                self.current_step = status
                self.step_started = time.monotonic()
                return
            line = rest
        if line.startswith("RUNNING "):
            self.current_case = line[len("RUNNING ") :].strip()
            self.current_step = f"RUN {self.current_case}"
            self.step_started = time.monotonic()
            self._next_slow_warn = 60
        elif line.startswith("PROGRESS "):
            self.current_step = f"PROG {line[len('PROGRESS '):].strip()}"
            self.step_started = time.monotonic()
        elif line.startswith(("SUM ", "COMPLETED ")):
            self.current_step = "DONE"
            self.step_started = time.monotonic()

    def _aligned(self, line):
        w = self.time_width
        dash = f"{'-':>{w}}"
        counter = re.match(r"^\[(\d+)/(\d+)\]\s*", line)
        job_num = (
            f"{int(counter[1]):>2}/{int(counter[2]):<2}".strip() if counter else ""
        )
        if counter:
            line = line[counter.end() :]
        if line.startswith("COMPLETED {"):
            try:
                counts = ast.literal_eval(line[len("COMPLETED ") :])
                if isinstance(counts, dict):
                    summary = "  ".join(
                        f"{_STATUS_SHORT.get(k, k)}={v}" for k, v in counts.items()
                    )
                    tag = "DONE" if counter else "COMP"
                    return f"{tag:<5} {dash}  {summary}".rstrip()
            except (SyntaxError, ValueError):
                pass
        parts = line.split(maxsplit=2)
        status = parts[0] if parts else "INFO"
        subject = parts[1] if len(parts) > 1 else ""
        rest = parts[2] if len(parts) > 2 else ""
        if counter and status == "LOADING":
            m = re.match(r"^seed=(\S+)\s+(\{.*\})$", rest)
            if m:
                try:
                    rt = ast.literal_eval(m[2])
                    dev_part = (
                        f"device_map={rt['device_map']!r}"
                        if rt.get("device") is None and rt.get("device_map") is not None
                        else f"device={rt.get('device')!r}"
                    )
                    dt_part = f"dtype={rt.get('dtype')!r}"
                    return f"JOB   {job_num:>{w}}  {subject} | {dev_part} | {dt_part} | seed={m[1]}"
                except (SyntaxError, ValueError):
                    pass
            return f"LOAD  {dash}  {subject} {rest}".rstrip()
        if status == "LOADING":
            return f"LOAD  {dash}  {subject} {rest}".rstrip()
        if status == "LOADED":
            dur = re.match(r"^\(([^)]+)\)\s*(.*)$", rest)
            if dur:
                return f"LOAD  {dur[1]:>{w}}  {subject} {dur[2]}".rstrip()
            return f"LOAD  {dash}  {subject} {rest}".rstrip()
        if status == "RUNNING":
            desc = _describe_case(subject)
            full = f"{subject} {rest}".strip()
            return (
                f"RUN   {dash}  {full} - {desc}"
                if desc and not rest
                else f"RUN   {dash}  {full}"
            )
        if status == "PROGRESS":
            elapsed_s = f"{max(0.0, time.monotonic() - self._bar_started):.2f}s"
            prog_text = f"{subject} {rest}".strip()
            if self.current_case:
                desc = _describe_case(self.current_case)
                suffix = f" ({desc})" if desc else ""
                return (
                    f"PROG  {elapsed_s:>{w}}  {self.current_case} - {prog_text}{suffix}"
                )
            return f"PROG  {elapsed_s:>{w}}  {prog_text}"
        if status == "COMPLETED":
            return f"COMP  {dash}  {subject} {rest}".rstrip()
        if status == "SUM":
            return f"SUM   {dash}  {subject} {rest}".strip()
        if status in _ALL_OUTCOMES:
            tag = _STATUS_SHORT.get(status, status)
            dur = re.match(r"^\(([^)]+)\)\s*(.*)$", rest)
            if dur:
                time_col, reason = dur[1], dur[2].strip()
            else:
                dur_sub = re.match(r"^\(([^)]+)\)$", subject)
                if dur_sub:
                    time_col = dur_sub[1]
                    sub_parts = rest.split(maxsplit=1)
                    subject = sub_parts[0] if sub_parts else ""
                    reason = sub_parts[1].strip() if len(sub_parts) > 1 else ""
                else:
                    time_col, reason = "-", rest.strip()
            if counter and re.match(r"^seed=\S+\s+\{", reason):
                tag = "DONE" if status == "PASS" else tag
                reason = re.sub(r"^seed=\S+\s+\{[^}]*\}\s*", "", reason).strip()
                base = f"{tag:<5} {job_num:>{w}}  {subject}".rstrip()
                return f"{base} - {reason}" if reason else base
            desc = _describe_case(subject) if not reason else ""
            base = f"{tag:<5} {time_col:>{w}}  {subject}".rstrip()
            tail = reason or desc
            return f"{base} - {tail}" if tail else base
        if line.startswith(("WARNING:", "WARNING ")):
            return f"WARN  {dash}  {line}"
        return f"INFO  {dash}  {line}"

    def _heartbeat(self):
        while not self.stop.wait(self.log_interval):
            with self.lock:
                if (
                    (self.enabled or self._log_file is not None)
                    and self.current_case
                    and time.monotonic() - self.step_started >= self._next_slow_warn
                ):
                    elapsed_s = f"{float(self._next_slow_warn):.2f}s"
                    desc = _describe_case(self.current_case)
                    suffix = f" ({desc})" if desc else ""
                    entry = (
                        f"[{self._stamp()}] PROG  {elapsed_s:>{self.time_width}}  "
                        f"{self.current_case} - still running{suffix}"
                    )[:2048]
                    bar_key = ("PROG", self.current_case)
                    if self._active_bar != bar_key or not self.lines:
                        self._flush_pending_bar()
                        self._active_bar = bar_key
                        self._bar_started = self.step_started
                        self.lines.append(entry)
                    else:
                        self.lines[-1] = entry
                    self._pending_file_bar = entry
                    self._next_slow_warn += 60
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
                if not line or line.startswith(_NOISY_PREFIXES):
                    continue
                self._track_state(line)
                clean_line = re.sub(r"^\[(\d+)/(\d+)\]\s*", "", line)
                is_prog = clean_line.startswith("PROGRESS ")
                is_dl = self._is_download_bar(clean_line)
                bar_key = None
                if is_prog:
                    bar_key = ("PROG", self.current_case)
                elif is_dl:
                    bar_key = ("DL", clean_line.split(":", 1)[0])
                if bar_key is not None:
                    if self._active_bar != bar_key:
                        self._flush_pending_bar()
                        self._active_bar = bar_key
                        self._bar_started = time.monotonic()
                        append_bar = True
                    else:
                        append_bar = False
                    if is_dl:
                        elapsed_s = (
                            f"{max(0.0, time.monotonic() - self._bar_started):.2f}s"
                        )
                        formatted = (
                            f"DL    {elapsed_s:>{self.time_width}}  {clean_line}"
                        )
                    else:
                        formatted = self._aligned(line)
                    entry = f"[{self._stamp()}] {formatted}"[:2048]
                    if append_bar or not self.lines:
                        self.lines.append(entry)
                    else:
                        self.lines[-1] = entry
                    self._pending_file_bar = entry
                    continue
                self._flush_pending_bar()
                entry = f"[{self._stamp()}] {self._aligned(line)}"[:2048]
                if self.lines and self.lines[-1] == entry:
                    continue
                self.lines.append(entry)
                if self._log_file is not None:
                    self._log_file.write(entry + "\n")
                    self._log_file.flush()
            if self.enabled and first:
                self._render()

    def _render(self):
        with self.lock:
            if not self.enabled or not self.lines:
                return
            elapsed = self._format_duration(time.monotonic() - self.started)
            step_s = int(max(0, time.monotonic() - self.step_started))
            job_part = f" | {self.current_job}" if self.current_job else ""
            counts_part = (
                f" | PASS={self.job_counts['PASS']} FAIL={self.job_counts['FAIL']}"
                if self.current_job
                else ""
            )
            header = f"Elapsed: {elapsed}{job_part} | {self.current_step} ({step_s}s){counts_part}"
            if self.handle is not None:
                from IPython.display import Pretty

                rendered_lines = (
                    [_colorize_line(line) for line in self.lines]
                    if self.log_color
                    else list(self.lines)
                )
                rendered_header = (
                    f"\x1b[1;35m{header}\x1b[0m" if self.log_color else header
                )
                current = f"{rendered_header}\n" + "\n".join(rendered_lines)
                if current == self._rendered:
                    return
                self._rendered = current
                self.handle.update(Pretty(current))
            else:
                body = "\n".join(self.lines)
                if body == self._rendered:
                    return
                self._rendered = body
                last = self.lines[-1]
                if getattr(self.output, "isatty", lambda: False)():
                    out_line = _colorize_line(last) if self.log_color else last
                    self.output.write("\r" + out_line[:200].ljust(200))
                else:
                    self.output.write(last + "\n")
                self.output.flush()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        with self.lock:
            self._flush_pending_bar()
            if self._log_file is not None:
                self._log_file.flush()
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
    global _CAPTURE_USERS, _CAPTURE_ROUTERS
    stream = _LogStream(progress)
    with _CAPTURE_LOCK:
        if _CAPTURE_USERS == 0:
            _CAPTURE_ROUTERS = (_StreamRouter(sys.stdout), _StreamRouter(sys.stderr))
            sys.stdout, sys.stderr = _CAPTURE_ROUTERS
        _CAPTURE_USERS += 1
    token = _CAPTURE_TARGET.set(stream)
    try:
        yield
    finally:
        _CAPTURE_TARGET.reset(token)
        try:
            stream.flush()
        finally:
            with _CAPTURE_LOCK:
                _CAPTURE_USERS -= 1
                if _CAPTURE_USERS == 0:
                    out, err = _CAPTURE_ROUTERS
                    if sys.stdout is out:
                        sys.stdout = out.fallback
                    if sys.stderr is err:
                        sys.stderr = err.fallback
                    _CAPTURE_ROUTERS = None
