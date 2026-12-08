"""Resolve native training run directories without importing training backends."""

from collections.abc import Mapping
from os import PathLike
from klygo import files
from .detection._checkpoint import checkpoint_metadata

_EXTENSIONS = {
    "TorchTinyYOLOV2Detect": (".pth", ".pt"),
    "FasterRCNNDetect": (".pth", ".pt"),
    "YOLODetect": (".pt",),
    "YOLOWorldDetect": (".pt",),
    "MMDetRTMDetDetect": (".pth",),
    "Detectron2FasterRCNNDetect": (".pth", ".pkl"),
    "PaddlePPYOLOEDetect": (".pdparams",),
    "RFDETRDetect": (".pth",),
    "SuperGradientsYOLONASDetect": (".pth",),
    "KerasTinyYOLOV2Detect": (".keras", ".h5"),
    "KerasCVYOLOV8Detect": (".keras", ".h5"),
    "KerasHubRetinaNetDetect": (".keras", ".h5"),
    "DFineDetect": (".keras", ".h5"),
}
_HF = {"DETRDetect", "GroundingDinoDetect", "Florence2Detect", "LocateAnythingDetect"}


def _one(candidates, role, root):
    candidates = sorted(set(candidates), key=str)
    if len(candidates) > 1:
        raise ValueError(
            f"Ambiguous {role} in {root}: {', '.join(map(str, candidates))}. Pass the exact file instead."
        )
    return candidates[0] if candidates else None


def _pointer(root, value, candidates):
    # Native logs can retain the old machine's absolute path after a run is moved.
    name = str(value).strip().replace("\\", "/")
    direct = files.path(name)
    if not direct.is_absolute():
        direct = root / direct
    resolved = files.resolve(direct)
    if resolved in candidates:
        return resolved
    matches = [p for p in candidates if p.name == name.rsplit("/", 1)[-1]]
    chosen = _one(matches, "checkpoint pointer", root)
    if chosen is None:
        raise FileNotFoundError(
            f"Recorded checkpoint does not exist inside {root}: {value}"
        )
    return chosen


def _select(root, candidates, *, hf=False):
    if hf:
        states = [root / "trainer_state.json"]
        if not files.is_file(states[0]):
            checkpoints = [
                p
                for p in candidates
                if p.name.startswith("checkpoint-")
                and p.name.removeprefix("checkpoint-").isdecimal()
            ]
            states = (
                [
                    max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))
                    / "trainer_state.json"
                ]
                if checkpoints
                else []
            )
        best = []
        for state in set(states):
            if files.is_file(state):
                value = files.load(state, verbose=False).get("best_model_checkpoint")
                if value:
                    best.append(_pointer(root, value, candidates))
        selected = _one(best, "best pretrained checkpoint", root)
        if selected is not None:
            return selected
    best = [
        p
        for p in candidates
        if p.stem.lower() == "best"
        or p.stem.lower().startswith(("best_", "best-", "best.", "checkpoint_best"))
        or p.stem.lower() in {"model_best", "ckpt_best"}
    ]
    selected = _one(best, "best checkpoint", root)
    if selected is not None:
        return selected
    pointer = root / "last_checkpoint"
    if files.is_file(pointer):
        return _pointer(root, pointer.read_text(encoding="utf-8"), candidates)
    last = [
        p
        for p in candidates
        if p.stem.lower()
        in {"last", "model_final", "ckpt_latest", "checkpoint_last", "resumable_last"}
    ]
    selected = _one(last, "last checkpoint", root)
    if selected is not None:
        return selected
    if hf:
        checkpoints = [
            p
            for p in candidates
            if p.name.startswith("checkpoint-")
            and p.name.removeprefix("checkpoint-").isdecimal()
        ]
        if checkpoints:
            return max(checkpoints, key=lambda p: int(p.name.split("-")[-1]))
    selected = _one(candidates, "checkpoint", root)
    if selected is None:
        raise FileNotFoundError(f"No supported native checkpoint found in {root}")
    return selected


def resolve_run(metadata):
    """Resolve model.weights in place after public parameter routing, before import."""
    options = metadata.get("model", {})
    weights = options.get("weights")
    if (
        weights is None
        or not isinstance(weights, (str, PathLike))
        or not files.is_dir(weights)
    ):
        return
    root = files.resolve(weights)
    implementation = metadata.get("class", "")
    kind = (
        implementation.rsplit(".", 1)[-1]
        if isinstance(implementation, str)
        else implementation.__name__
    )
    if (
        kind not in _HF
        and kind not in _EXTENSIONS
        and kind != "TensorFlowSSDMobileNetV2Detect"
    ):
        return
    if kind in _HF and files.is_file(root / "config.json"):
        return
    if kind in {
        "DFineDetect",
        "KerasHubRetinaNetDetect",
        "KerasCVYOLOV8Detect",
    } and files.is_file(root / "config.json"):
        return  # Native preset directories already own their deserialization.
    paths = [files.resolve(p) for p in files.find(root, "*") if files.is_file(p)]
    if kind in _HF:
        candidates = [
            p.parent
            for p in paths
            if p.name == "config.json"
            and any(
                files.is_file(p.parent / name)
                for name in (
                    "model.safetensors",
                    "pytorch_model.bin",
                    "model.safetensors.index.json",
                    "pytorch_model.bin.index.json",
                )
            )
        ]
        exported = [
            p
            for p in candidates
            if p.parent == root and p.name in {"export", "exported"}
        ]
        options["weights"] = str(
            _one(exported, "pretrained export", root)
            or _select(root, candidates, hf=True)
        )
        return
    if kind == "TensorFlowSSDMobileNetV2Detect":
        chosen = _one(
            [p.parent for p in paths if p.name == "saved_model.pb"],
            "SavedModel export",
            root,
        )
        if chosen is None:
            raise FileNotFoundError(
                f"No SavedModel export found in {root}; export the native training checkpoint first"
            )
    elif kind in _EXTENSIONS:
        candidates = [
            p
            for p in paths
            if p.suffix.lower() in _EXTENSIONS[kind]
            and ".backup" not in p.name
            and ".tmp." not in p.name
        ]
        if kind == "RFDETRDetect":
            total = [p for p in candidates if p.stem == "checkpoint_best_total"]
            chosen = _one(total, "best total checkpoint", root) or _select(
                root, candidates
            )
        else:
            chosen = _select(root, candidates)
    options["weights"] = str(chosen)
    if kind in {"YOLODetect", "YOLOWorldDetect"}:
        return  # Ultralytics checkpoints own their complete model metadata.
    saved = {}
    # Reuse recorded class names, never infer vocabulary from a head's size.
    for name in (
        "args.yaml",
        "infer_cfg.yml",
        "infer_cfg.yaml",
    ):
        path = root / name
        if files.is_file(path):
            settings = files.load(path, verbose=False)
            if isinstance(settings, Mapping):
                names = settings.get(
                    "class_names", settings.get("names", settings.get("label_list"))
                )
                if names is not None:
                    saved["names"] = names
    saved.update(checkpoint_metadata({**options, "weights": root}))
    sidecar = files.path(str(chosen) + ".json")
    if files.is_file(sidecar):
        selected_metadata = files.load(sidecar, verbose=False)
        architecture = selected_metadata.get("model_config")
        if isinstance(architecture, str) and not files.path(architecture).is_absolute():
            selected_metadata["model_config"] = str(chosen.parent / architecture)
        saved.update(selected_metadata)
    explicit = options.get("checkpoint_metadata")
    if explicit is not None:
        saved.update(
            explicit
            if isinstance(explicit, Mapping)
            else files.load(explicit, verbose=False)
        )
    config_suffix = {
        "MMDetRTMDetDetect": ".py",
        "Detectron2FasterRCNNDetect": ".yaml",
        "PaddlePPYOLOEDetect": ".yml",
    }.get(kind)
    if (
        config_suffix
        and not options.get("model_config")
        and not saved.get("model_config")
    ):
        configs = [
            p
            for p in paths
            if p.parent == root
            and (
                p.suffix.lower() == config_suffix
                or config_suffix in {".yaml", ".yml"}
                and p.suffix.lower() in {".yaml", ".yml"}
            )
            and p.stem not in {"args", "data", "native_data", "infer_cfg"}
        ]
        preferred = [p for p in configs if p.stem in {"training_config", "config"}]
        architecture = _one(preferred or configs, "training config", root)
        if architecture is None:
            raise FileNotFoundError(
                f"No training config found in {root}; pass model_config explicitly"
            )
        saved["model_config"] = str(architecture)
    architecture = saved.get("model_config")
    if isinstance(architecture, str) and not files.path(architecture).is_absolute():
        saved["model_config"] = str(root / architecture)
    if saved:
        options["checkpoint_metadata"] = saved
