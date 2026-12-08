"""Lazy object-detection model classes."""

import importlib


_CLASS_MODULES = {
    "Detector": "base",
    "SuperGradientsYOLONASDetect": "detectors.super_gradients_yolo_nas",
    "RFDETRDetect": "detectors.roboflow_rf_detr",
    "TorchTinyYOLOV2Detect": "detectors.torch_tiny_yolov2",
    "KerasTinyYOLOV2Detect": "detectors.keras_tiny_yolov2",
    "Florence2Detect": "detectors.huggingface_florence2",
    "DETRDetect": "detectors.huggingface_detr",
    "GroundingDinoDetect": "detectors.huggingface_grounding_dino",
    "YOLODetect": "detectors.ultralytics_yolo",
    "YOLOWorldDetect": "detectors.ultralytics_yolo_world",
    "LocateAnythingDetect": "detectors.huggingface_locate_anything",
    "FasterRCNNDetect": "detectors.torchvision_faster_rcnn",
    "DFineDetect": "detectors.keras_hub_dfine",
    "KerasHubRetinaNetDetect": "detectors.keras_hub_retinanet",
    "KerasCVYOLOV8Detect": "detectors.keras_cv_yolov8",
    "Detectron2FasterRCNNDetect": "detectors.detectron2_faster_rcnn",
    "MMDetRTMDetDetect": "detectors.mmdet_rtmdet",
    "TensorFlowSSDMobileNetV2Detect": "detectors.tensorflow_ssd_mobilenet_v2",
    "PaddlePPYOLOEDetect": "detectors.paddle_ppyoloe",
}


_LAZY_SUBMODULES = {"results", "hooks", "functional", "base"}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        value = importlib.import_module(f".{name}", __name__)
        globals()[name] = value
        return value
    module_name = _CLASS_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_CLASS_MODULES) | _LAZY_SUBMODULES)


__all__ = list(_CLASS_MODULES) + sorted(_LAZY_SUBMODULES)
