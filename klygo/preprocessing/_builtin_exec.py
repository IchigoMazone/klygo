from __future__ import annotations

import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2 as cv
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from klygo import validators
from .core import Compose, Operation, _to_array, _to_pil, compose, execute_operation


Size = Union[int, Tuple[int, int]]



from .core import Operation
from .transforms import (
    _gray_array,
    _pair,
    _resampling,
    _size,
    _trace,
    brightness,
    contrast,
    crop,
    flip,
    hue,
    resize,
    rotate,
    saturation,
)
import numpy as np
import cv2 as cv
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

def _kernel(value: Any) -> np.ndarray:
    if isinstance(value, int):
        return np.ones((value, value), dtype=np.uint8)
    return np.asarray(value, dtype=np.uint8)


def _resolve_other(value: Any) -> Any:
    from .core import materialize

    if value.__class__.__name__ == "LazyImage":
        return materialize(value, "pil", cache=False)
    return value


def execute_builtin(
    value: Any,
    operation: Operation,
    trace: List[Dict[str, Any]],
    *,
    rng: Optional[random.Random] = None,
) -> Any:
    name, p = operation.name, operation.params
    active_rng = rng if rng is not None else random
    before = _size(value) if operation.changes_geometry and name != "tile" else None

    if name == "pil_method":
        return getattr(_to_pil(value), p["method"])(*p["args"], **p["kwargs"])

    if name == "crop":
        result = _to_pil(value).crop(p["box"])
        _trace(trace, operation, before, result.size, box=p["box"])
        return result
    if name == "center_crop":
        image, (width, height) = _to_pil(value), p["size"]
        left, top = max(0, (image.width - width) // 2), max(0, (image.height - height) // 2)
        result = image.crop((left, top, left + width, top + height))
        _trace(trace, operation, before, result.size, box=(left, top, left + width, top + height))
        return result
    if name in ("resize", "thumbnail", "contain"):
        image, target = _to_pil(value), p["size"]
        if name != "resize" or p.get("keep_ratio"):
            result = ImageOps.contain(image, target, _resampling(p.get("interpolation", "bilinear")))
        else:
            result = image.resize(target, _resampling(p.get("interpolation", "bilinear")))
        _trace(trace, operation, before, result.size, scale=(result.width / before[0], result.height / before[1]))
        return result
    if name in ("cover", "fit"):
        image, target = _to_pil(value), p["size"]
        scale_value = max(target[0] / image.width, target[1] / image.height)
        resized_size = (max(1, round(image.width * scale_value)), max(1, round(image.height * scale_value)))
        resized = image.resize(resized_size, _resampling(p["interpolation"]))
        centering = p.get("centering", (0.5, 0.5))
        left = max(0, round((resized.width - target[0]) * centering[0]))
        top = max(0, round((resized.height - target[1]) * centering[1]))
        result = resized.crop((left, top, left + target[0], top + target[1]))
        _trace(trace, operation, before, result.size, scale=scale_value, crop=(left, top))
        return result
    if name == "letterbox":
        image, target = _to_pil(value), p["size"]
        scale_value = min(target[0] / image.width, target[1] / image.height)
        resized_size = (max(1, round(image.width * scale_value)), max(1, round(image.height * scale_value)))
        resized = image.resize(resized_size, Image.Resampling.BILINEAR)
        output_size = target
        if p.get("stride"):
            stride_value = int(p["stride"])
            output_size = tuple(int(np.ceil(v / stride_value) * stride_value) for v in target)
        left, top = (output_size[0] - resized.width) // 2, (output_size[1] - resized.height) // 2
        result = Image.new(image.mode, output_size, p["color"])
        result.paste(resized, (left, top))
        _trace(trace, operation, before, result.size, scale=scale_value, padding=(left, top, output_size[0] - resized.width - left, output_size[1] - resized.height - top))
        return result
    if name == "pad":
        result = ImageOps.expand(_to_pil(value), border=p["padding"], fill=p["color"])
        padding = p["padding"]
        if isinstance(padding, int):
            padding = (padding, padding, padding, padding)
        elif len(padding) == 2:
            padding = (padding[0], padding[1], padding[0], padding[1])
        _trace(trace, operation, before, result.size, padding=tuple(padding))
        return result
    if name == "flip":
        result = _to_pil(value)
        if p["horizontal"]:
            result = ImageOps.mirror(result)
        if p["vertical"]:
            result = ImageOps.flip(result)
        _trace(trace, operation, before, result.size, horizontal=p["horizontal"], vertical=p["vertical"])
        return result
    if name == "rotate":
        result = _to_pil(value).rotate(p["angle"], _resampling(p["interpolation"]), expand=p["expand"], fillcolor=p["fill"])
        _trace(trace, operation, before, result.size, angle=p["angle"], expand=p["expand"])
        return result
    if name == "transpose":
        methods = {
            "flip_left_right": Image.Transpose.FLIP_LEFT_RIGHT,
            "flip_top_bottom": Image.Transpose.FLIP_TOP_BOTTOM,
            "rotate_90": Image.Transpose.ROTATE_90,
            "rotate_180": Image.Transpose.ROTATE_180,
            "rotate_270": Image.Transpose.ROTATE_270,
            "transpose": Image.Transpose.TRANSPOSE,
            "transverse": Image.Transpose.TRANSVERSE,
        }
        result = _to_pil(value).transpose(methods[str(p["method"]).lower()])
        _trace(trace, operation, before, result.size, method=p["method"])
        return result
    if name in ("affine", "perspective", "warp"):
        image = _to_pil(value)
        target = p.get("size") or image.size
        method = Image.Transform.AFFINE if name == "affine" else Image.Transform.PERSPECTIVE
        result = image.transform(target, method, p["matrix"], Image.Resampling.BILINEAR, fillcolor=p["fill"])
        _trace(trace, operation, before, result.size, matrix=p["matrix"])
        return result
    if name == "tile":
        image, (tile_width, tile_height) = _to_pil(value), p["size"]
        overlap = min(max(p["overlap"], 0.0), 0.95)
        step_x, step_y = max(1, int(tile_width * (1 - overlap))), max(1, int(tile_height * (1 - overlap)))
        return [image.crop((x, y, min(x + tile_width, image.width), min(y + tile_height, image.height))) for y in range(0, image.height, step_y) for x in range(0, image.width, step_x)]

    if name in ("auto_orient", "strip_exif"):
        source_image = _to_pil(value)
        orientation = source_image.getexif().get(274, 1) if name == "auto_orient" else 1
        image = ImageOps.exif_transpose(source_image) if name == "auto_orient" else source_image.copy()
        if name == "strip_exif":
            image.info.pop("exif", None)
        else:
            _trace(trace, operation, before, image.size, orientation=orientation)
        return image

    if name == "convert_color":
        source, target = p["source"], p["target"]
        image = _to_pil(value)
        if target in ("RGB", "RGBA", "L", "CMYK"):
            return image.convert(target)
        array = np.asarray(image.convert("RGB"))
        source = "RGB" if source == "AUTO" else source
        code = getattr(cv, f"COLOR_{source}2{target}", None)
        if code is None:
            raise ValueError(f"Unsupported color conversion: {source} -> {target}")
        return cv.cvtColor(array, code)
    if name == "grayscale":
        gray = ImageOps.grayscale(_to_pil(value))
        return gray if p["channels"] == 1 else gray.convert("RGB")
    if name == "add_alpha":
        array = _to_array(value)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.shape[-1] == 4:
            return array
        alpha = np.full(array.shape[:2] + (1,), p["value"], dtype=array.dtype)
        return np.concatenate((array, alpha), axis=-1)
    if name == "remove_alpha":
        image = _to_pil(value).convert("RGBA")
        background = Image.new("RGBA", image.size, tuple(p["background"]) + (255,) if len(p["background"]) == 3 else p["background"])
        return Image.alpha_composite(background, image).convert("RGB")
    if name in ("select_channels", "swap_channels"):
        key = "channels" if name == "select_channels" else "order"
        return _to_array(value)[..., list(p[key])]

    if name in ("brightness", "contrast", "saturation"):
        enhancer = {"brightness": ImageEnhance.Brightness, "contrast": ImageEnhance.Contrast, "saturation": ImageEnhance.Color}[name]
        return enhancer(_to_pil(value)).enhance(p["factor"])
    if name == "hue":
        array = cv.cvtColor(np.asarray(_to_pil(value).convert("RGB")), cv.COLOR_RGB2HSV)
        array[..., 0] = (array[..., 0].astype(np.int16) + int(p["value"] * 180)) % 180
        return cv.cvtColor(array, cv.COLOR_HSV2RGB)
    if name == "gamma":
        array = _to_array(value).astype(np.float32) / 255.0
        return np.clip(np.power(array, p["value"]) * 255.0, 0, 255).astype(np.uint8)
    if name in ("temperature", "tint"):
        array = _to_array(_to_pil(value).convert("RGB")).astype(np.float32)
        amount = p["value"]
        if name == "temperature":
            array[..., 0] *= 1 + amount
            array[..., 2] *= 1 - amount
        else:
            array[..., 1] *= 1 + amount
        return np.clip(array, 0, 255).astype(np.uint8)
    if name == "white_balance":
        array = _to_array(_to_pil(value).convert("RGB")).astype(np.float32)
        means = array.reshape(-1, 3).mean(axis=0)
        target = means.mean()
        return np.clip(array * (target / np.maximum(means, 1e-6)), 0, 255).astype(np.uint8)
    if name == "autocontrast":
        return ImageOps.autocontrast(_to_pil(value), cutoff=p["cutoff"])
    if name == "equalize":
        return ImageOps.equalize(_to_pil(value))
    if name == "clahe":
        image = _to_pil(value)
        array = np.asarray(image.convert("RGB"))
        lab = cv.cvtColor(array, cv.COLOR_RGB2LAB)
        lab[..., 0] = cv.createCLAHE(p["clip_limit"], p["grid_size"]).apply(lab[..., 0])
        return cv.cvtColor(lab, cv.COLOR_LAB2RGB)
    if name == "invert":
        return ImageOps.invert(_to_pil(value).convert("RGB"))
    if name == "solarize":
        return ImageOps.solarize(_to_pil(value), p["threshold"])
    if name == "posterize":
        return ImageOps.posterize(_to_pil(value).convert("RGB"), p["bits"])
    if name == "colorize":
        return ImageOps.colorize(_to_pil(value).convert("L"), p["black"], p["white"], p["mid"])

    if name == "box_blur":
        return _to_pil(value).filter(ImageFilter.BoxBlur(p["radius"]))
    if name == "gaussian_blur":
        kernel = p["kernel"] + (p["kernel"] % 2 == 0)
        return cv.GaussianBlur(_to_array(value), (kernel, kernel), p["sigma"])
    if name == "median_blur":
        kernel = max(3, p["kernel"] + (p["kernel"] % 2 == 0))
        return cv.medianBlur(_to_array(value).astype(np.uint8), kernel)
    if name == "bilateral_filter":
        return cv.bilateralFilter(_to_array(value).astype(np.uint8), p["diameter"], p["sigma_color"], p["sigma_space"])
    if name == "sharpen":
        return ImageEnhance.Sharpness(_to_pil(value)).enhance(1 + p["amount"])
    if name == "unsharp_mask":
        return _to_pil(value).filter(ImageFilter.UnsharpMask(p["radius"], int(p["amount"] * 100), p["threshold"]))
    if name == "denoise":
        array = _to_array(_to_pil(value).convert("RGB"))
        return cv.fastNlMeansDenoisingColored(array, None, p["strength"], p["strength"], 7, 21)
    if name in ("detail", "smooth", "emboss", "find_edges"):
        image_filter = {"detail": ImageFilter.DETAIL, "smooth": ImageFilter.SMOOTH, "emboss": ImageFilter.EMBOSS, "find_edges": ImageFilter.FIND_EDGES}[name]
        return _to_pil(value).filter(image_filter)
    if name == "convolve":
        kernel = p["kernel"]
        result = cv.filter2D(_to_array(value), -1, kernel)
        if p["scale"] is not None:
            result = result / p["scale"]
        return np.clip(result + p["offset"], 0, 255).astype(np.uint8)

    threshold_modes = {"binary": cv.THRESH_BINARY, "binary_inv": cv.THRESH_BINARY_INV, "truncate": cv.THRESH_TRUNC, "to_zero": cv.THRESH_TOZERO, "to_zero_inv": cv.THRESH_TOZERO_INV}
    if name == "threshold":
        _, result = cv.threshold(_gray_array(value), p["value"], p["max_value"], threshold_modes[p["mode"]])
        return result
    if name == "adaptive_threshold":
        method = cv.ADAPTIVE_THRESH_GAUSSIAN_C if p["method"].lower() == "gaussian" else cv.ADAPTIVE_THRESH_MEAN_C
        block_size = max(3, p["block_size"] + (p["block_size"] % 2 == 0))
        return cv.adaptiveThreshold(_gray_array(value), 255, method, threshold_modes[p["mode"]], block_size, p["constant"])
    if name in ("otsu_threshold", "triangle_threshold"):
        extra = cv.THRESH_OTSU if name == "otsu_threshold" else cv.THRESH_TRIANGLE
        _, result = cv.threshold(_gray_array(value), 0, 255, threshold_modes[p["mode"]] | extra)
        return result

    if name == "morphology":
        array, kernel = _to_array(value), _kernel(p["kernel"])
        if p["operation"] == "erode":
            return cv.erode(array, kernel, iterations=p["iterations"])
        if p["operation"] == "dilate":
            return cv.dilate(array, kernel, iterations=p["iterations"])
        codes = {"open": cv.MORPH_OPEN, "close": cv.MORPH_CLOSE, "gradient": cv.MORPH_GRADIENT, "tophat": cv.MORPH_TOPHAT, "blackhat": cv.MORPH_BLACKHAT}
        return cv.morphologyEx(array, codes[p["operation"]], kernel, iterations=p["iterations"])

    if name == "canny":
        return cv.Canny(_gray_array(value), p["low"], p["high"], apertureSize=p["aperture_size"])
    if name in ("sobel", "scharr"):
        gray = _gray_array(value)
        gradient = cv.Sobel(gray, cv.CV_32F, p["dx"], p["dy"], ksize=p["kernel"]) if name == "sobel" else cv.Scharr(gray, cv.CV_32F, p["dx"], p["dy"])
        return cv.convertScaleAbs(gradient)
    if name == "laplacian":
        return cv.convertScaleAbs(cv.Laplacian(_gray_array(value), cv.CV_32F, ksize=p["kernel"]))

    if name in ("cast", "rescale", "normalize", "clamp", "channels_first", "channels_last", "add_batch_dimension", "remove_batch_dimension"):
        array = _to_array(value)
        if name == "cast":
            return array.astype(p["dtype"])
        if name == "rescale":
            return array.astype(np.float32) * p["scale"]
        if name == "normalize":
            result = array.astype(np.float32)
            if p["scale"] is not None:
                result = result / float(p["scale"])
            mean, std = p["mean"], p["std"]
            if mean is not None:
                result = result - np.asarray(mean, dtype=np.float32)
            if std is not None:
                result = result / np.asarray(std, dtype=np.float32)
            return result
        if name == "clamp":
            return np.clip(array, p["min_value"], p["max_value"])
        if name == "channels_first" and array.ndim == 3 and array.shape[-1] in (1, 3, 4):
            return np.transpose(array, (2, 0, 1))
        if name == "channels_last" and array.ndim == 3 and array.shape[0] in (1, 3, 4):
            return np.transpose(array, (1, 2, 0))
        if name == "add_batch_dimension":
            return np.expand_dims(array, 0)
        if name == "remove_batch_dimension" and array.ndim > 0 and array.shape[0] == 1:
            return array[0]
        return array
    if name == "tensor":
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorch is required for preprocessing.tensor()") from exc
        result = torch.from_numpy(np.array(_to_array(value), copy=True, order="C"))
        dtype = getattr(torch, p["dtype"], None)
        if dtype is None:
            raise ValueError(f"Unsupported torch dtype: {p['dtype']}")
        result = result.to(dtype=dtype)
        return result.to(p["device"]) if p["device"] else result

    if name == "apply_mask":
        image = _to_pil(value)
        mask_image = _to_pil(_resolve_other(p["mask"])).convert("L").resize(image.size)
        return Image.composite(image, Image.new(image.mode, image.size), mask_image)
    if name == "composite":
        foreground, background = _to_pil(_resolve_other(p["foreground"])), _to_pil(_resolve_other(p["background"]))
        mask_image = _to_pil(_resolve_other(p["mask"])).convert("L")
        return Image.composite(foreground, background.resize(foreground.size), mask_image.resize(foreground.size))
    if name in ("blend", "alpha_composite"):
        first, second = _to_pil(value), _to_pil(_resolve_other(p["other"])).resize(_to_pil(value).size)
        return Image.blend(first.convert("RGBA"), second.convert("RGBA"), p["alpha"]) if name == "blend" else Image.alpha_composite(first.convert("RGBA"), second.convert("RGBA"))
    if name in ("add", "subtract", "difference", "multiply"):
        first, second = _to_array(value), _to_array(_resolve_other(p["other"]))
        if first.shape != second.shape:
            second = cv.resize(second, (first.shape[1], first.shape[0]))
        if name == "add":
            return cv.addWeighted(first, p["scale"], second, p["scale"], 0)
        if name == "subtract":
            return cv.subtract(first, second)
        if name == "difference":
            return cv.absdiff(first, second)
        return cv.multiply(first, second, scale=1 / 255)

    if name == "seed":
        random.seed(p["value"])
        np.random.seed(p["value"])
        return value
    if name in ("random_apply", "random_choice"):
        selected = p["operation"] if name == "random_apply" and active_rng.random() < p["probability"] else None
        if name == "random_choice":
            selected = active_rng.choice(p["operations"])
        if selected is None:
            return value
        operations = selected.operations if isinstance(selected, Compose) else (selected,)
        result = value
        for selected_operation in operations:
            result = execute_operation(result, selected_operation, trace, rng=rng)
        return result
    if name == "random_crop":
        image, target = _to_pil(value), p["size"]
        left = active_rng.randint(0, max(0, image.width - target[0]))
        top = active_rng.randint(0, max(0, image.height - target[1]))
        result = image.crop((left, top, left + target[0], top + target[1]))
        _trace(trace, operation, before, result.size, box=(left, top, left + target[0], top + target[1]))
        return result
    if name == "random_resize":
        width = active_rng.randint(p["min_size"][0], p["max_size"][0])
        height = active_rng.randint(p["min_size"][1], p["max_size"][1])
        result = _to_pil(value).resize((width, height), Image.Resampling.BILINEAR)
        _trace(trace, operation, before, result.size, scale=(width / before[0], height / before[1]))
        return result
    if name == "random_flip":
        if active_rng.random() >= p["probability"]:
            return value
        selected = flip(p["horizontal"], p["vertical"])
        return execute_builtin(value, selected, trace, rng=rng)
    if name == "random_rotate":
        selected = rotate(active_rng.uniform(*p["angle_range"]), p["expand"])
        return execute_builtin(value, selected, trace, rng=rng)
    if name == "color_jitter":
        result = _to_pil(value)
        for key, enhancer in (("brightness", ImageEnhance.Brightness), ("contrast", ImageEnhance.Contrast), ("saturation", ImageEnhance.Color)):
            amount = p[key]
            if amount:
                result = enhancer(result).enhance(active_rng.uniform(max(0, 1 - amount), 1 + amount))
        if p["hue"]:
            result = execute_builtin(result, globals()["hue"](active_rng.uniform(-p["hue"], p["hue"])), trace, rng=rng)
        return result
    if name == "random_erasing":
        array = _to_array(value).copy()
        if active_rng.random() >= p["probability"]:
            return array
        area = array.shape[0] * array.shape[1] * active_rng.uniform(*p["scale"])
        side = max(1, int(area ** 0.5))
        height, width = min(side, array.shape[0]), min(side, array.shape[1])
        top, left = active_rng.randint(0, array.shape[0] - height), active_rng.randint(0, array.shape[1] - width)
        array[top : top + height, left : left + width] = p["value"]
        return array

    raise ValueError(f"Unknown preprocessing operation: {name}")

