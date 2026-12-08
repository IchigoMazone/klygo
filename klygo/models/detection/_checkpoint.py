"""Optional native checkpoint metadata; no new checkpoint or trainer abstraction."""

from collections.abc import Mapping
from klygo import files


def checkpoint_metadata(options, checkpoint=None):
    """Read a native checkpoint's metadata, optional JSON sidecar and overrides."""
    result = {}
    weights = options.get("weights")
    if weights is not None:
        path = files.path(weights)
        sidecar = path / "klygo-checkpoint.json" if files.is_dir(path) else files.path(str(path) + ".json")
        if files.is_file(sidecar):
            result.update(files.load(sidecar, verbose=False))
    explicit = options.get("checkpoint_metadata")
    if explicit is not None:
        result.update(explicit if isinstance(explicit, Mapping) else files.load(explicit, verbose=False))
    if checkpoint is not None:
        for key in ("names", "model_config", "preprocessing", "num_classes", "format_version", "model_id"):
            if key in checkpoint:
                result[key] = checkpoint[key]
    if options.get("class_names") is not None:
        result["names"] = options["class_names"]
    if options.get("model_config") is not None:
        result["model_config"] = options["model_config"]
    return result


def class_names(value):
    """Validate a known vocabulary without inventing names from class counts."""
    if value is None:
        raise ValueError("Custom checkpoints require class names in native metadata, checkpoint_metadata or class_names")
    if isinstance(value, (str, bytes)):
        raise TypeError("Class names must be a mapping or sequence of names, not a string")
    names = dict(value) if isinstance(value, Mapping) else dict(enumerate(value))
    count = len(names)
    names = {int(cid) if isinstance(cid, str) and cid.isdecimal() else cid: name for cid, name in names.items()}
    if len(names) != count:
        raise ValueError("Class IDs collide after integer normalization")
    if not names or any(isinstance(cid, bool) or not isinstance(cid, int) or cid < 0 or not isinstance(name, str) or not name.strip() for cid, name in names.items()):
        raise ValueError("Class names must map non-negative integer IDs to non-empty strings")
    return names
