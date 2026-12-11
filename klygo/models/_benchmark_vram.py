"""Optional NVIDIA device-level memory measurements for benchmark workers."""

from collections.abc import Mapping
import csv
import os
import re
import subprocess
import sys

from klygo import files


PLACEMENT_FILE = "vram-devices.json"


def _query(kind, fields):
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=3, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return csv.reader(completed.stdout.splitlines(), skipinitialspace=True)


def _uuid(value):
    return str(value).strip().lower().removeprefix("gpu-")


def _gpu_memory():
    return {
        _uuid(row[1]): (int(row[0]), int(row[2]))
        for row in _query("gpu", "index,uuid,memory.used")
        if len(row) == 3 and row[0].isdigit() and row[2].isdigit()
    }


def _cuda_index(device):
    if type(device) is int:
        return device if device >= 0 else None
    if device is None:
        return None
    match = re.search(r"(?:^|/device:)(?:cuda|gpu)(?::(\d+))?$", str(device), re.I)
    return int(match[1] or 0) if match else None


def _model_devices(model, report):
    native = getattr(model, "model", None)
    placement = getattr(native, "hf_device_map", None)
    if isinstance(placement, Mapping) and placement:
        devices = list(placement.values())
    else:
        params = getattr(native, "parameters", None)
        first = next(iter(params()), None) if callable(params) else None
        device = getattr(first, "device", getattr(native, "device", None))
        if device is None and model is not None:
            device = model.metadata.get("model", {}).get("device")
        devices = [device]
    for case in (report or {}).get("cases", ()):
        if case.get("id") == "device_map/auto":
            details = case.get("details") or {}
            devices.extend((details.get("hf_device_map") or {}).values())
            devices.extend(details.get("actual_devices") or ())
    return sorted({index for device in devices if (index := _cuda_index(device)) is not None})


def _save_vram_devices(path, model, report=None):
    """Persist GPU identities before the worker frees its CUDA context."""
    try:
        indices = _model_devices(model, report)
        devices = {}
        torch = sys.modules.get("torch")
        if indices and torch is not None and torch.cuda.is_initialized():
            for index in indices:
                try:
                    uuid = getattr(torch.cuda.get_device_properties(index), "uuid", None)
                except (RuntimeError, ValueError, AssertionError):
                    continue
                if uuid:
                    devices[_uuid(uuid)] = f"cuda:{index}"
        if not devices:
            # Other backends may have a CUDA context without importing PyTorch.
            physical = {
                _uuid(row[1]) for row in _query("compute-apps", "pid,gpu_uuid")
                if len(row) == 2 and row[0] == str(os.getpid())
            }
            devices = dict.fromkeys(physical)
            if len(physical) == 1 and len(indices) == 1:
                devices = dict.fromkeys(physical, f"cuda:{indices[0]}")
        if not devices and not indices:
            return
        previous = files.load(path, verbose=False) if files.is_file(path) else {}
        devices = {**previous.get("devices", {}), **devices}
        indices = sorted(set(previous.get("indices", ())) | set(indices))
        files.save(
            path, {"devices": devices, "indices": indices}, overwrite=True, verbose=False
        )
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
        # Telemetry is optional. It must never change a model job's outcome.
        return


def _vram_lines(before, path):
    try:
        placement = files.load(path, verbose=False) if files.is_file(path) else {}
    except (OSError, ValueError):
        return
    devices = placement.get("devices", {})
    indices = placement.get("indices", ())
    if not devices and not indices:
        return
    after = _gpu_memory()
    if not devices and indices and len(before) == 1 and indices == [0]:
        devices = dict.fromkeys(before, "cuda:0")
    for uuid, label in sorted(devices.items(), key=lambda row: (row[1] or "", row[0])):
        if uuid not in before or uuid not in after:
            continue
        index, prior = before[uuid]
        _, later = after[uuid]
        yield (
            f"VRAM {label or f'gpu:{index}'} | used before job: {prior} MiB | "
            f"used after worker exit: {later} MiB"
        )
    if indices and not (devices.keys() & before.keys() & after.keys()):
        yield "VRAM measurement unavailable for worker GPU placement"
