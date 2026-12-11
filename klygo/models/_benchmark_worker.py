"""Internal entry point for one benchmark job in its target interpreter."""

import importlib.metadata
import sys

import klygo
from klygo import files
from ._benchmark import _environment, _ISOLATED_WORKER
from ._benchmark_logging import _Progress, _capture, _event_sink
from ._benchmark_subprocess import _PROTOCOL
from ._benchmark_vram import PLACEMENT_FILE
from .benchmark import _run


def main(arguments):
    if len(arguments) != 2:
        raise ValueError("Expected a request and result path")
    request_path, result_path = arguments
    if request_path == "--probe":
        identity = _environment(probe_torch=False)
        identity.pop("gpu")
        versions = {}
        for item in importlib.metadata.distributions():
            name = item.metadata.get("Name")
            if name:
                versions.setdefault(name, item.version)
        identity.update(
            protocol=_PROTOCOL,
            klygo_version=klygo.__version__,
            python_executable=sys.executable,
            versions=versions,
        )
        files.save(result_path, identity, verbose=False)
        return

    request = files.load(request_path, verbose=False)
    if request["protocol"] != _PROTOCOL:
        raise ValueError("Unsupported benchmark worker protocol")
    output = sys.stdout

    def send(message):
        output.write(message + "\n")
        output.flush()

    token = _ISOLATED_WORKER.set(True)
    try:
        with _event_sink(send), _Progress(False) as progress, _capture(progress):
            source = request["model_source"]
            label = (source.get("model_id") or source.get("class") or "custom-model"
                     if isinstance(source, dict) else source)
            progress.update(f"LOADING {label}")
            outcome = _run(
                source, request["loading"], request["options"], request["allow_remote_code"],
                validate_profile=True,
                placement_path=files.path(result_path).parent / PLACEMENT_FILE if request.get('vram') else None,
            )
        files.save(
            result_path, {"protocol": _PROTOCOL, "id": request["id"], "outcome": outcome},
            verbose=False,
        )
    finally:
        _ISOLATED_WORKER.reset(token)


if __name__ == "__main__":
    main(sys.argv[1:])
