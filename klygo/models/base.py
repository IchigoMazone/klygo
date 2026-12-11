"""Abstract base class for all AI models in Klygo (`klygo.models.base`).

LAYER 1: High-level API interface providing predict, benchmark, help, metadata, and settings.
Hardware management is deferred to the underlying backend model.
"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
import os
from typing import Dict, Any, Optional, List, Mapping, Union

from box import Box

from . import utils

__all__ = ["BaseModel"]


class BaseModel(ABC):
    """Abstract model wrapper with metadata, settings, and introspection.

    Subclasses implement ``predict``, ``benchmark``, and ``help``. Backend
    inference remains the responsibility of the concrete implementation.
    """

    def __init__(
        self,
        metadata: Optional[Dict[str, Any]] = None,
        backend: Optional[str] = None,
        model_id: Optional[str] = None,
        task: Optional[str] = None,
        **kwargs,
    ) -> None:
        self.state: str = "LOADING"
        self._runtime_metadata: ContextVar[Optional[Box]] = ContextVar(
            f"klygo_runtime_metadata_{id(self)}",
            default=None,
        )
        self._metadata = Box(utils.normalize_metadata(metadata))
        self.details = Box(self.metadata.get("details") or {})
        self.flags = tuple(utils.parameter_groups(self.metadata))
        self.model_id: str = str(model_id or self.metadata.get("model_id", "custom-model"))
        self._backend: Optional[str] = (
            backend or self.metadata.get("backend") or self.details.get("backend")
        )
        self.task: str = str(
            task or self.metadata.get("task") or self.details.get("task") or "Universal"
        )
        self.status: str = str(
            self.metadata.get("status") or self.details.get("status") or "active"
        )
        self.replacement: Optional[str] = (
            self.metadata.get("replacement") or self.details.get("replacement")
        )
        self.class_name: str = f"{self.__class__.__module__}.{self.__class__.__qualname__}"
        self._settings: Dict[str, Any] = utils.parameter_groups(self.metadata)
        self._env_info: Optional[Dict[str, Any]] = (
            dict(self.metadata.get("environment"))
            if isinstance(self.metadata.get("environment"), Mapping)
            else None
        )
        self.state = "READY"

    @property
    def env(self) -> Optional[Dict[str, Any]]:
        """Safe runtime environment metadata for this loaded model."""
        return dict(self._env_info) if self._env_info is not None else None

    @property
    def backend(self) -> str:
        """Auto-detect backend from ``self._backend``, ``KLYGO_BACKEND`` env var, ``self.model``, or metadata."""
        if getattr(self, "_backend", None):
            return self._backend
        env_backend = os.environ.get("KLYGO_BACKEND")
        if env_backend:
            return env_backend
        model = getattr(self, "model", None)
        if model is not None:
            mod_cls = getattr(getattr(model, "__class__", None), "__module__", "")
            if "keras" in mod_cls or hasattr(model, "save_to_preset"):
                return "Keras"
            if "ultralytics" in mod_cls or hasattr(model, "predictor"):
                return "Ultralytics"
            if "transformers" in mod_cls or hasattr(model, "save_pretrained"):
                return "Hugging Face"
            if "torch" in mod_cls:
                return "PyTorch"
        return self.metadata.get("backend", "PyTorch")

    @backend.setter
    def backend(self, value: str) -> None:
        self._backend = value
        if hasattr(self, "metadata") and isinstance(self.metadata, dict):
            self.metadata["backend"] = value

    def suppress_warnings(self) -> Any:
        """Delegate to :func:`klygo.models.utils.suppress_warnings` to silence noisy framework warnings."""
        return utils.suppress_warnings()

    # =========================================================================
    # INTROSPECTION
    # =========================================================================
    def supports(self, op_name: str) -> bool:
        d = object.__getattribute__(self, '__dict__')
        class_member = getattr(type(self), op_name, None)
        instance_member = d.get(op_name)
        return callable(class_member) or callable(instance_member)

    def has_flag(self, name: str) -> bool:
        """Return whether the model declares a parameter-group flag."""
        return str(name) in self.flags

    def methods(self) -> List[str]:
        cls_attrs = [m for m in dir(type(self)) if not m.startswith('_')]
        return sorted(m for m in cls_attrs if callable(getattr(type(self), m, None)))

    def info(self) -> Dict[str, Any]:
        """Return model architecture, backend, state, and active settings as a dictionary."""
        result: Dict[str, Any] = {
            "class_name": self.class_name,
            "model_id": self.model_id,
            "backend": self.backend,
            "task": self.task,
            "state": self.state,
            "flags": list(self.flags),
            "settings": self.settings,
        }
        if hasattr(type(self), "predict_config"):
            result["predict_config"] = self.predict_config
        if self.params:
            result["params"] = dict(self.params)
        return result

    def export(
        self,
        output_path: Union[str, os.PathLike[str]] = "config.json",
        *,
        overwrite: bool = False,
    ) -> None:
        """Export the resolved Klygo model configuration to ``config.json``.

        Parameters
        ----------
        output_path : str or os.PathLike[str], default="config.json"
            Destination JSON file.
        overwrite : bool, default=False
            Allow an existing ``config.json`` to be replaced.

        Returns
        -------
        None

        Raises
        ------
        FileExistsError
            If the destination exists and overwrite is disabled.
        ValueError
            If the destination does not use the ``.json`` extension.
        """
        from klygo import files

        config = self._metadata.to_dict()
        config["model_id"] = self.model_id
        config["class"] = config.get("class") or self.class_name
        output_path = files.path(output_path)
        if files.extension(output_path).lower() != ".json":
            raise ValueError("Model configuration export requires a .json file.")
        files.save(
            output_path,
            config,
            overwrite=overwrite,
            verbose=False,
        )

    # =========================================================================
    # PROPERTIES: config, settings, params
    # =========================================================================
    @property
    def metadata(self) -> Box:
        """Return call-local runtime metadata or the model defaults."""
        runtime = self._runtime_metadata.get()
        return runtime if runtime is not None else self._metadata

    @metadata.setter
    def metadata(self, value: Mapping[str, Any]) -> None:
        self._metadata = Box(utils.normalize_metadata(value))

    @contextmanager
    def _use_metadata(self, value: Mapping[str, Any]):
        """Expose runtime metadata through ``self.metadata`` for one call."""
        boxed = value if isinstance(value, Box) else Box(value)
        token = self._runtime_metadata.set(boxed)
        try:
            yield
        finally:
            self._runtime_metadata.reset(token)

    @property
    def params(self) -> Dict[str, Any]:
        s = getattr(self, "_settings", {})
        combined: Dict[str, Any] = {}
        for k, v in s.items():
            if isinstance(v, dict):
                combined.update(v)
            else:
                combined[k] = v
        return combined

    @property
    def config(self) -> Any:
        """Return the inner model's ``config`` if available, otherwise fall back to Klygo ``_settings``."""
        model = object.__getattribute__(self, "__dict__").get("model")
        if model is not None and hasattr(model, "config") and model.config is not None:
            return model.config
        return self._settings

    @config.setter
    def config(self, value: Any) -> None:
        if isinstance(value, dict):
            self._settings = dict(value)
        else:
            model = object.__getattribute__(self, "__dict__").get("model")
            if model is not None and hasattr(model, "config"):
                model.config = value
            else:
                self._settings = value

    @property
    def settings(self) -> Dict[str, Any]:
        return getattr(self, "_settings", {})

    @settings.setter
    def settings(self, value: Dict[str, Any]) -> None:
        self._settings = dict(value)

    # =========================================================================
    # ABSTRACT CONTRACT
    # =========================================================================
    @abstractmethod
    def predict(self, *args, **kwargs) -> Any:
        raise NotImplementedError

    @abstractmethod
    def benchmark(self, *args, **kwargs) -> Dict[str, Any]:
        """Measure completed inference using the already loaded native model.

        Implementations own their timing and native synchronization. Temporary
        inference overrides must not alter remembered prediction settings or
        reload/move the model; device, dtype and device_map belong to load().
        """
        raise NotImplementedError

    @abstractmethod
    def help(self) -> Dict[str, Any]:
        raise NotImplementedError
