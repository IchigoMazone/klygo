"""Single-optimizer Torch training with native checkpoints and normalized reports."""

from collections.abc import Iterator, Mapping
from copy import deepcopy
import json
import math
import random
import tempfile
import time
import uuid

import numpy as np

from klygo import files, reports, utils, validators

__all__ = ["train"]

_METADATA = {"backend", "task", "model_id", "names", "model_config", "preprocessing"}


def _metadata(value):
    validators.validate_type(value, Mapping, "metadata")
    if any(not isinstance(key, str) for key in value):
        raise TypeError("Model metadata field names must be strings")
    if set(value) - _METADATA:
        raise ValueError(
            f"Unsupported model metadata fields: {sorted(set(value) - _METADATA)}"
        )
    value = deepcopy(dict(value))
    for key in ("preprocessing", "model_config"):
        if key in value:
            validators.validate_type(value[key], Mapping, key)
    if any(
        key in value.get("preprocessing", {}) for key in ("native", "stream", "packed")
    ):
        raise ValueError("Inference execution flags do not belong in model metadata")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "Model metadata must contain finite JSON-serializable values"
        ) from exc
    return value


def _move(value, device):
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        result = value.copy()
        for key, item in value.items():
            result[key] = _move(item, device)
        return result
    if isinstance(value, Mapping):
        return type(value)({key: _move(item, device) for key, item in value.items()})
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_move(item, device) for item in value))
    if isinstance(value, (tuple, list)):
        return type(value)(_move(item, device) for item in value)
    return value


def _sample_count(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.shape[0] if value.ndim else 1
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, (list, tuple)) and value:
        return _sample_count(value[0])
    return 1


def _default_step(model, batch, *, criterion, device):
    del device
    if not isinstance(batch, (tuple, list)) or len(batch) != 2:
        raise ValueError(
            "Default step requires (inputs, targets); provide train_step for complex batches"
        )
    inputs, targets = batch
    return {
        "loss": criterion(model(inputs), targets),
        "num_samples": _sample_count(inputs),
    }


def _scalar(value, name):
    import torch

    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar")
        value = value.detach().item()
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a numeric scalar")
    return float(value)


def _accumulate(totals, counts, values):
    validators.validate_type(values, Mapping, "step result")
    weight = _scalar(values.get("num_samples", 1), "num_samples")
    if not math.isfinite(weight) or weight <= 0 or not weight.is_integer():
        raise ValueError("num_samples must be a positive integer")
    for key, value in values.items():
        if key == "num_samples":
            continue
        if (
            not isinstance(key, str)
            or not key
            or key in {"epoch", "step", "time", "train/loss"}
            or key.startswith(("val/", "lr/"))
        ):
            raise ValueError(
                "Step metrics must have nonempty names and must not collide with reserved coordinates"
            )
        if value is None:
            totals.setdefault(key, 0.0)
            counts.setdefault(key, 0.0)
            continue
        value = _scalar(value, key)
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite metric: {key}")
        totals[key] = totals.get(key, 0.0) + value * weight
        counts[key] = counts.get(key, 0.0) + weight


def _means(totals, counts):
    return {
        key: value / counts[key] if counts.get(key) else None
        for key, value in totals.items()
    }


def _validate_loader(loader, name):
    if not hasattr(loader, "__iter__") or isinstance(loader, Iterator):
        raise TypeError(f"{name} must be a re-iterable loader, not a one-shot iterator")
    if hasattr(loader, "__len__") and len(loader) == 0:
        raise ValueError(f"{name} must not be empty")


def _signature(model, optimizer, scheduler):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = [
        [names.get(id(parameter)) for parameter in group["params"]]
        for group in optimizer.param_groups
    ]
    flat = [name for group in groups for name in group]
    if not flat or None in flat or len(flat) != len(set(flat)):
        raise ValueError(
            "Optimizer must reference unique parameters of the supplied model"
        )
    if not any(
        parameter.requires_grad
        for group in optimizer.param_groups
        for parameter in group["params"]
    ):
        raise ValueError("Optimizer has no trainable model parameters")
    return {
        "optimizer": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        "parameters": groups,
        "scheduler": (
            None
            if scheduler is None
            else f"{type(scheduler).__module__}.{type(scheduler).__qualname__}"
        ),
    }


def _scheduler(scheduler, optimizer):
    import torch

    if scheduler is None:
        return
    if not isinstance(
        scheduler,
        (
            torch.optim.lr_scheduler.LRScheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        ),
    ):
        raise TypeError(
            "scheduler must be a native epoch scheduler or ReduceLROnPlateau"
        )
    if scheduler.optimizer is not optimizer:
        raise ValueError("Scheduler must reference the supplied optimizer")
    if isinstance(
        scheduler,
        (torch.optim.lr_scheduler.OneCycleLR, torch.optim.lr_scheduler.CyclicLR),
    ):
        raise ValueError(
            "Per-update schedulers are unsupported; use an epoch scheduler"
        )
    for child in getattr(scheduler, "_schedulers", ()):
        _scheduler(child, optimizer)


def _generators(loader):
    import torch

    result = {}
    for name, owner in (
        ("loader", loader),
        ("sampler", getattr(loader, "sampler", None)),
        (
            "batch_sampler",
            getattr(getattr(loader, "batch_sampler", None), "sampler", None),
        ),
    ):
        generator = getattr(owner, "generator", None)
        if isinstance(generator, torch.Generator):
            result[name] = generator
    return result


def _rng(loader, validation_loader=None):
    import torch

    numpy = np.random.get_state()
    generators = {key: value.get_state() for key, value in _generators(loader).items()}
    state = {
        "python": random.getstate(),
        "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:]),
        "torch": torch.get_rng_state(),
        "loader_generators": generators,
    }
    state["validation_generators"] = {
        key: value.get_state() for key, value in _generators(validation_loader).items()
    }
    if "sampler" in generators:
        state["sampler"] = generators["sampler"]
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state, loader, validation_loader=None):
    import torch

    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.asarray(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state["torch"].cpu())
    generators = _generators(loader)
    saved = state.get("loader_generators", {})
    if not saved and "sampler" in state:
        saved = {"sampler": state["sampler"]}
    for key, value in saved.items():
        if key not in generators:
            raise ValueError(f"Resume loader is missing its saved {key} generator")
        generators[key].set_state(value.cpu())
    validation_generators = _generators(validation_loader)
    for key, value in state.get("validation_generators", {}).items():
        if key not in validation_generators:
            raise ValueError(
                f"Resume validation loader is missing its saved {key} generator"
            )
        validation_generators[key].set_state(value.cpu())
    if "cuda" in state and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError(
                "Resume CUDA RNG device count differs from this environment"
            )
        torch.cuda.set_rng_state_all(state["cuda"])


def _checkpoint(path, state):
    import torch

    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".pending", delete=False
    ) as stream:
        temporary = files.path(stream.name)
    try:
        torch.save(state, temporary)
        # Structured files.save cannot encode Torch states; replace one binary entry atomically.
        temporary.replace(path)
    finally:
        files.remove(temporary, missing_ok=True)


def _selection(monitor, mode, metrics):
    if monitor is None or monitor == "loss":
        monitor = "val/loss" if "val/loss" in metrics else "train/loss"
    if (
        monitor not in metrics
        or metrics[monitor] is None
        or not math.isfinite(metrics[monitor])
    ):
        raise ValueError(f"Monitored metric is missing or nonfinite: {monitor}")
    if mode is None:
        if "loss" in monitor.lower():
            mode = "min"
        elif monitor.lower().rsplit("/", 1)[-1] in {
            "accuracy",
            "acc",
            "map50-95",
            "map50",
            "precision",
            "recall",
            "f1",
        }:
            mode = "max"
        else:
            raise ValueError("Set mode='min' or 'max' explicitly for this monitor")
    return monitor, mode


def _validation(model, loader, criterion, device, amp):
    import torch

    totals, counts = {}, {}
    for batch in loader:
        with torch.autocast(device.type, enabled=amp):
            values = _default_step(
                model, _move(batch, device), criterion=criterion, device=device
            )
        _accumulate(totals, counts, values)
    if not totals:
        raise ValueError("Validation loader produced no batches")
    return _means(totals, counts)


def _resume_history(root, state):
    rows = (
        files.load(root / "results.csv", verbose=False)
        if files.is_file(root / "results.csv")
        else []
    )
    rows = [row for row in rows if int(row["epoch"]) <= state["epoch"]]
    epochs = [int(row["epoch"]) for row in rows]
    if state["epoch"] not in epochs:
        rows.append(
            {
                "epoch": state["epoch"],
                "step": state["global_step"],
                "time": state["training_time"],
                **state["metrics"],
            }
        )
    if [int(row["epoch"]) for row in rows] != list(range(1, state["epoch"] + 1)):
        raise ValueError("Resume requires the original consecutive results.csv history")
    return rows


def train(
    model,
    train_loader,
    optimizer,
    *,
    val_loader=None,
    criterion=None,
    scheduler=None,
    metadata=None,
    train_step=None,
    validation_step=None,
    epochs=100,
    device="auto",
    amp=False,
    patience=20,
    monitor=None,
    mode=None,
    clip_grad=None,
    seed=42,
    resume=None,
    output="runs/train",
    verbose=True,
):
    """Train a caller-owned Torch model with one optimizer and native checkpoints.

    Parameters
    ----------
    model : torch.nn.Module
        Caller-created native architecture. Seed before construction if needed.
    train_loader : iterable
        Re-iterable batches; the trainer moves tensor leaves to the device.
    optimizer : torch.optim.Optimizer
        One optimizer referencing parameters of model.
    val_loader : iterable, optional
        Full validation loader; omitted validation defaults to training-loss selection.
    criterion : callable, optional
        Required by the default supervised (inputs, targets) step.
    scheduler : object, optional
        Native epoch scheduler or ReduceLROnPlateau; per-update schedules are rejected.
    metadata : mapping, optional
        JSON-serializable model_id, names, model_config, preprocessing, backend, task.
    train_step : callable, optional
        (model, batch, *, criterion, device) -> scalar differentiable loss plus metrics
        in a dict. Optional num_samples weights batch aggregation; no backward/step.
    validation_step : callable, optional
        (model, loader, *, criterion, device) -> full-dataset scalar metric dict.
        Runs under eval and no_grad; custom validation owns device transfer/autocast.
    epochs : int, default=100
        Total target epochs, including resumed epochs.
    device : str or torch.device, default='auto'
        Auto selects CUDA when available, otherwise CPU.
    amp : bool, default=False
        CUDA float16 with scaling, or CPU bfloat16 without scaling; other AMP devices fail.
    patience : int or None, default=20
        Non-improving completed epochs before stopping; None disables early stopping.
    monitor : str, optional
        Recorded metric; None/'loss' selects val/loss, otherwise train/loss.
    mode : {'min', 'max'}, optional
        Loss minimizes; known accuracy/AP metrics maximize. Others require a mode.
    clip_grad : float, optional
        Positive gradient norm bound, applied after AMP unscaling.
    seed : int, default=42
        Seeds process RNG; caller-owned model initialization is not repeated.
    resume : str or os.PathLike, optional
        Trusted full checkpoint, with its original run metadata/history in output.
    output : str or os.PathLike, default='runs/train'
        New empty directory, or the matching complete resumed run directory.
    verbose : bool, default=True
        Print one completed-epoch summary per epoch.

    Returns
    -------
    dict
        The six-field reports.load(format='torch') report, using the training monitor.

    Raises
    ------
    ValueError
        Invalid configuration, callback result, monitor or incompatible resume.
    FileExistsError
        A fresh run would overwrite an existing nonempty directory.
    ImportError
        Torch is unavailable. TensorBoard is optional.

    Notes
    -----
    Default loss assumes batch means and weights by the leading input tensor
    dimension. Custom steps default to equal batch weights unless num_samples is
    supplied. Only completed epochs are checkpointed; files are individually atomic.
    Use one training process per run. Distributed/multi-optimizer loops and exact
    worker-RNG replay are outside this contract.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError('Torch training requires pip install "klygo[torch]"') from exc
    validators.validate_type(model, torch.nn.Module, "model")
    validators.validate_type(optimizer, torch.optim.Optimizer, "optimizer")
    validators.validate_count(epochs, "epochs", minimum=1)
    validators.validate_count(seed, "seed", minimum=0)
    if seed >= 2**32:
        raise ValueError("seed must be less than 2**32")
    if patience is not None:
        validators.validate_count(patience, "patience", minimum=1)
    validators.validate_type(amp, bool, "amp")
    validators.validate_type(verbose, bool, "verbose")
    if mode not in (None, "min", "max"):
        raise ValueError("mode must be None, 'min' or 'max'")
    if monitor is not None and (not isinstance(monitor, str) or not monitor):
        raise ValueError("monitor must be a nonempty string or None")
    if clip_grad is not None and (
        isinstance(clip_grad, bool)
        or not isinstance(clip_grad, (int, float))
        or not math.isfinite(clip_grad)
        or clip_grad <= 0
    ):
        raise ValueError("clip_grad must be a positive finite number or None")
    if isinstance(
        model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)
    ):
        raise ValueError(
            "Distributed and DataParallel training are outside this trainer's scope"
        )
    _validate_loader(train_loader, "train_loader")
    if val_loader is not None:
        _validate_loader(val_loader, "val_loader")
    if validation_step is not None and val_loader is None:
        raise ValueError("validation_step requires val_loader")
    if train_step is None and not callable(criterion):
        raise ValueError(
            "Default training requires a callable criterion or custom train_step"
        )
    if val_loader is not None and validation_step is None and not callable(criterion):
        raise ValueError(
            "Default validation requires a callable criterion or custom validation_step"
        )
    for name, callback in (
        ("train_step", train_step),
        ("validation_step", validation_step),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable")
    supplied_metadata = _metadata({} if metadata is None else metadata)
    _scheduler(scheduler, optimizer)
    signature = _signature(model, optimizer, scheduler)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    if amp and device.type not in {"cpu", "cuda"}:
        raise ValueError("AMP is supported only on CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    model.to(device)
    if signature != _signature(model, optimizer, scheduler):
        raise ValueError(
            "Device transfer changed optimizer parameter references; move model before constructing optimizer"
        )
    if isinstance(criterion, torch.nn.Module):
        criterion.to(device)
    root = files.resolve(output)
    state = None
    rows = []
    start, global_step, duration, stale, best_epoch, best_metrics = (
        0,
        0,
        0.0,
        0,
        None,
        {},
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not {
            "state_dict",
            "optimizer",
            "rng_state",
            "config",
            "epoch",
            "metrics",
            "best_epoch",
            "best_metrics",
            "training_time",
            "global_step",
            "early_stopping",
        }.issubset(state):
            raise ValueError("Resume requires a complete native trainer checkpoint")
        if not files.is_file(root / "args.yaml"):
            raise ValueError(
                "Resume requires the original args.yaml and results.csv run directory"
            )
        previous = files.load(root / "args.yaml", verbose=False)
        saved = state["config"]
        if saved.get("run_id"):
            if previous.get("run_id") != saved["run_id"]:
                raise ValueError("Resume checkpoint belongs to another output run")
        elif not files.resolve(resume).is_relative_to(root):
            raise ValueError("Legacy resume requires its original run directory")
        if saved.get("optimizer_signature", signature) != signature:
            raise ValueError(
                "Resume optimizer parameter groups or scheduler are incompatible"
            )
        if saved.get("optimizer", type(optimizer).__name__) != type(optimizer).__name__:
            raise ValueError("Resume optimizer type differs from the checkpoint")
        if bool(state.get("scheduler")) != (scheduler is not None):
            raise ValueError("Resume must preserve the scheduler configuration")
        if saved.get("amp", amp) != amp:
            raise ValueError("Resume must preserve the AMP configuration")
        for key, value in supplied_metadata.items():
            if key in state and state[key] != value:
                raise ValueError(f"Resume model metadata differs: {key}")
        supplied_metadata = {
            **{key: state[key] for key in _METADATA if key in state},
            **supplied_metadata,
        }
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        if scaler.is_enabled() and not state.get("scaler"):
            raise ValueError("Resume checkpoint lacks the required AMP scaler state")
        scaler.load_state_dict(state.get("scaler", {}))
        start, global_step, duration, stale = (
            state["epoch"],
            state["global_step"],
            state["training_time"],
            state["early_stopping"],
        )
        best_epoch, best_metrics = state["best_epoch"], state["best_metrics"]
        monitor = saved.get("monitor") if monitor is None else monitor
        mode = saved.get("mode") if mode is None else mode
        monitor, mode = _selection(monitor, mode, state["metrics"])
        if saved.get("monitor") and monitor != saved["monitor"]:
            raise ValueError("Resume must preserve monitor")
        if saved.get("mode") and mode != saved["mode"]:
            raise ValueError("Resume must preserve monitor mode")
        if (
            monitor not in best_metrics
            or best_metrics[monitor] is None
            or not math.isfinite(best_metrics[monitor])
        ):
            raise ValueError("Resume best metric does not match its monitor")
        rows = _resume_history(root, state)
        _restore_rng(state["rng_state"], train_loader, val_loader)
    else:
        if files.exists(root) and (not files.is_dir(root) or files.list_entries(root)):
            raise FileExistsError(
                "Use a new empty output directory or resume its checkpoint"
            )
    if epochs < start:
        raise ValueError("epochs must include already completed resume epochs")
    files.mkdir(root / "weights")
    config = {
        "trainer": "klygo.training.torch",
        "run_id": (
            state["config"].get("run_id", uuid.uuid4().hex)
            if state
            else uuid.uuid4().hex
        ),
        "seed": seed,
        "epochs": epochs,
        "device": str(device),
        "amp": amp,
        "patience": patience,
        "clip_grad": clip_grad,
        "monitor": monitor,
        "mode": mode,
        "optimizer": type(optimizer).__name__,
        "optimizer_signature": signature,
        "scheduler": None if scheduler is None else type(scheduler).__name__,
        "torch_version": str(torch.__version__),
        **supplied_metadata,
    }
    if state:
        config = {**state["config"], **config}
        if best_epoch == start:
            _checkpoint(root / "weights/best.pth", state)
        else:
            best_path = root / "weights/best.pth"
            if not files.is_file(best_path):
                raise FileNotFoundError(
                    "Resume requires the earlier best checkpoint in the run directory"
                )
            recorded_best = torch.load(best_path, map_location="cpu", weights_only=True)
            if recorded_best.get("epoch") != best_epoch or recorded_best.get(
                "config", {}
            ).get("run_id") != state["config"].get("run_id"):
                raise ValueError(
                    "Restore the best checkpoint matching the selected resume state"
                )
            del recorded_best
        if files.resolve(resume) != files.resolve(root / "weights/last.pth"):
            _checkpoint(root / "weights/last.pth", state)
        files.save(root / "results.csv", rows, overwrite=True, verbose=False)
    files.save(root / "args.yaml", config, overwrite=True, verbose=False)
    state = None  # Release checkpoint tensor copies before continuing optimization.
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        pass
    else:
        writer = SummaryWriter(str(root / "tensorboard"))
    original_training = model.training
    try:
        with (root / "train.log").open("a", encoding="utf-8") as log:
            for epoch in range(start, epochs):
                if patience is not None and stale >= patience:
                    break
                begin = time.perf_counter()
                model.train()
                totals, counts = {}, {}
                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, enabled=amp):
                        values = (train_step or _default_step)(
                            model,
                            _move(batch, device),
                            criterion=criterion,
                            device=device,
                        )
                    validators.validate_type(values, Mapping, "train_step result")
                    loss = values.get("loss")
                    if (
                        not isinstance(loss, torch.Tensor)
                        or loss.ndim != 0
                        or not loss.requires_grad
                    ):
                        raise ValueError(
                            "train_step must return a scalar differentiable loss tensor"
                        )
                    _accumulate(totals, counts, values)
                    scaler.scale(loss).backward()
                    if clip_grad is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        global_step += 1
                if not totals:
                    raise ValueError("Training loader produced no batches")
                means = _means(totals, counts)
                metrics = {
                    (key if key.startswith("train/") else f"train/{key}"): value
                    for key, value in means.items()
                }
                if len(metrics) != len(means):
                    raise ValueError(
                        "Training metric names collide after prefix normalization"
                    )
                if val_loader is not None:
                    model.eval()
                    with torch.no_grad():
                        validation = (
                            validation_step(
                                model, val_loader, criterion=criterion, device=device
                            )
                            if validation_step
                            else _validation(model, val_loader, criterion, device, amp)
                        )
                    validators.validate_type(
                        validation, Mapping, "validation_step result"
                    )
                    for key, value in validation.items():
                        if (
                            not isinstance(key, str)
                            or not key
                            or key in {"epoch", "step", "time", "num_samples"}
                            or key.startswith(("train/", "lr/"))
                        ):
                            raise ValueError(
                                "Validation metric collides with training coordinates"
                            )
                        key = "val/loss" if key == "loss" else key
                        if key in metrics:
                            raise ValueError(f"Validation metric names collide: {key}")
                        metrics[key] = None if value is None else _scalar(value, key)
                monitor, mode = _selection(monitor, mode, metrics)
                config.update(monitor=monitor, mode=mode)
                score = metrics[monitor]
                best = best_metrics.get(monitor)
                improved = best is None or (
                    score < best if mode == "min" else score > best
                )
                stale = 0 if improved else stale + 1
                if improved:
                    best_epoch, best_metrics = epoch + 1, dict(metrics)
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if scheduler.mode != mode:
                        raise ValueError(
                            "ReduceLROnPlateau mode must match the training monitor mode"
                        )
                    scheduler.step(score)
                elif scheduler is not None:
                    scheduler.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                duration += time.perf_counter() - begin
                row = {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "time": duration,
                    **metrics,
                    **{
                        f"lr/pg{index}": group["lr"]
                        for index, group in enumerate(optimizer.param_groups)
                    },
                }
                checkpoint = {
                    "format_version": 1,
                    "backend": "torch",
                    "task": "Supervised-Learning",
                    **supplied_metadata,
                    "state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": None if scheduler is None else scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng_state": _rng(train_loader, val_loader),
                    "config": config,
                    "metrics": utils.exclude_keys(row, ["epoch", "step", "time"]),
                    "best_metrics": best_metrics,
                    "best_epoch": best_epoch,
                    "early_stopping": stale,
                    "training_time": duration,
                }
                _checkpoint(root / "weights/last.pth", checkpoint)
                if improved:
                    _checkpoint(root / "weights/best.pth", checkpoint)
                rows.append(row)
                files.save(root / "results.csv", rows, overwrite=True, verbose=False)
                files.save(root / "args.yaml", config, overwrite=True, verbose=False)
                if writer:
                    for key, value in row.items():
                        if key not in {"epoch", "step"} and value is not None:
                            writer.add_scalar(key, value, global_step)
                    writer.flush()
                message = f"epoch={epoch+1} step={global_step} {monitor}={score:.6g} time_s={duration:.3f}"
                log.write(message + "\n")
                log.flush()
                if verbose:
                    print(message, flush=True)
    finally:
        model.train(original_training)
        if writer:
            writer.close()
    return reports.load(root, format="torch", best=monitor, mode=mode)
