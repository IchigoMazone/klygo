"""Safe subprocess stream handling, logging, and notebook-compatible output sinks."""

from datetime import datetime
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, TextIO

from ._security import redact_text, validate_argv


def _stream_is_tty(stream: Any) -> bool:
    """Check whether a stream supports TTY operations without assuming fileno()."""
    if stream is None:
        return False
    isatty = getattr(stream, "isatty", None)
    if callable(isatty):
        try:
            return bool(isatty())
        except Exception:
            return False
    return False


def _format_line(line: str, *, env_name: str = "", job_name: str = "") -> str:
    """Format a received child output line with timestamp and prefixes."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prefix = f"[{stamp}]"
    if env_name:
        prefix = f"{prefix} [{env_name}]"
    if job_name:
        prefix = f"{prefix} [{job_name}]"
    return f"{prefix} {redact_text(line)}"


def _terminate_process_tree(process: subprocess.Popen[Any]) -> None:
    """Best-effort termination of a child process and its descendants."""
    if process.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            process.terminate()
    except Exception:
        try:
            process.kill()
        except Exception:
            pass
    try:
        process.wait(timeout=5)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def run_logged_command(
    argv: Sequence[str],
    *,
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[str | Path] = None,
    timeout: Optional[float] = None,
    env_name: str = "",
    job_name: str = "",
    sink: Optional[Callable[[str], None]] = None,
    log_path: Optional[Path] = None,
    stream: Optional[TextIO] = None,
    capture_limit: int = 4096,
) -> tuple[int, list[str]]:
    """Run a subprocess with safe pipe draining, UTF-8 decoding, and bounded capture."""
    cmd = validate_argv(list(argv))
    out_stream = sys.stdout if stream is None else stream
    _ = _stream_is_tty(out_stream)

    line_queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=1024)
    captured: list[str] = []
    lock = threading.Lock()
    log_file: Optional[TextIO] = None

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a", encoding="utf-8", errors="replace")

    def emit(raw_line: str) -> None:
        formatted = _format_line(raw_line, env_name=env_name, job_name=job_name)
        with lock:
            if len(captured) < capture_limit:
                captured.append(raw_line)
            if log_file is not None:
                log_file.write(formatted + "\n")
                log_file.flush()
            if sink is not None:
                try:
                    sink(formatted)
                except Exception:
                    pass
            elif out_stream is not None and not getattr(out_stream, "closed", False):
                try:
                    out_stream.write(formatted + "\n")
                    out_stream.flush()
                except Exception:
                    pass

    def reader(pipe: Any) -> None:
        try:
            buffer = ""
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                buffer += chunk
                while "\n" in buffer or "\r" in buffer:
                    nl_idx = buffer.find("\n")
                    cr_idx = buffer.find("\r")
                    if nl_idx == -1:
                        idx = cr_idx
                    elif cr_idx == -1:
                        idx = nl_idx
                    else:
                        idx = min(nl_idx, cr_idx)
                    segment = buffer[:idx]
                    buffer = buffer[idx + 1:]
                    if segment:
                        line_queue.put(segment)
            if buffer:
                line_queue.put(buffer)
        finally:
            line_queue.put(None)

    def consumer() -> None:
        while True:
            item = line_queue.get()
            if item is None:
                break
            emit(item)

    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    process = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=creationflags,
    )

    read_thread = threading.Thread(target=reader, args=(process.stdout,), daemon=True)
    write_thread = threading.Thread(target=consumer, daemon=True)
    read_thread.start()
    write_thread.start()

    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_process_tree(process)
        read_thread.join(timeout=2)
        write_thread.join(timeout=2)
        raise TimeoutError(f"Command timed out after {timeout}s: {' '.join(cmd)}")
    except BaseException:
        _terminate_process_tree(process)
        raise
    finally:
        read_thread.join(timeout=2)
        write_thread.join(timeout=2)
        if process.stdout is not None:
            try:
                process.stdout.close()
            except Exception:
                pass
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass

    return returncode, captured


def passthrough_native_command(
    argv: Iterable[str],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> int:
    """Invoke a native tool directly, inheriting handles only when valid."""
    cmd = validate_argv(list(argv))
    stdin_valid = hasattr(sys.stdin, "fileno")
    stdout_valid = hasattr(sys.stdout, "fileno")
    stderr_valid = hasattr(sys.stderr, "fileno")

    if stdin_valid and stdout_valid and stderr_valid:
        try:
            sys.stdin.fileno()
            sys.stdout.fileno()
            sys.stderr.fileno()
            completed = subprocess.run(cmd, env=dict(env) if env is not None else None, check=False)
            return int(completed.returncode)
        except Exception:
            pass

    returncode, _ = run_logged_command(cmd, env=env)
    return returncode
