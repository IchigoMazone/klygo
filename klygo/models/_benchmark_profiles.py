"""Expand load-time runtime choices without moving caller-owned models."""

from collections.abc import Mapping
from itertools import product

from klygo import validators
from ._benchmark import _digest

_KEYS = ("device", "dtype", "device_map")


def _choices(value, name):
    values = list(value) if isinstance(value, (list, tuple)) else [value]
    if not values:
        raise ValueError(f"{name} must not be an empty list")
    unique = {}
    for item in values:
        if isinstance(item, (list, tuple)):
            raise ValueError(f"{name} choices must not contain nested lists")
        unique.setdefault(_digest(item), item)
    return list(unique.values())


def _profiles(loading, common):
    """Per-model options replace common axes; non-null maps own placement."""
    validators.validate_type(loading, Mapping, "load_options entry")
    options = dict(loading)
    group = dict(options.pop("model", {}))
    axes, active = {}, set()
    for key in _KEYS:
        supplied = []
        if key in options:
            supplied.append(options.pop(key))
        if f"model_{key}" in options:
            supplied.append(options.pop(f"model_{key}"))
        if key in group:
            supplied.append(group.pop(key))
        if len(supplied) > 1:
            raise ValueError(f"Specify {key} only once in load_options")
        value = supplied[0] if supplied else common[key]
        if supplied or value is not None:
            active.add(key)
        axes[key] = _choices(value, key)
    for key, value in group.items():
        prefixed = f"model_{key}"
        if prefixed in options:
            raise ValueError(f"Specify {key} only once in load_options")
        options[prefixed] = value
    if not active:
        return [({}, options)]
    result = []
    for dtype, mapping in product(axes["dtype"], axes["device_map"]):
        devices = axes["device"] if mapping is None else [None]
        for device in devices:
            runtime = dict(device=device, dtype=dtype, device_map=mapping)
            parameters = {key: runtime[key] for key in active}
            if mapping is not None:
                parameters["device"] = None
            elif device is not None:
                parameters["device_map"] = None
            # Prefixes also clear saved values with None without colliding with
            # the positional model argument of models.load().
            result.append(
                (
                    runtime,
                    {
                        **options,
                        **{f"model_{key}": value for key, value in parameters.items()},
                    },
                )
            )
    return result
