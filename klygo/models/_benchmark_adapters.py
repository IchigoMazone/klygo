"""Backend reference calls and conversion contexts for common benchmark evaluation.

Public Raw/Native/Managed timings use Detector.predict and its existing forward.
Reference calls remain available for direct-backend parity tests; they are not
Raw mode. Evaluation conversion never replaces the caller's native payload.
"""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass

from klygo import utils
from .detection.functional import source_size

ADAPTERS = {
    "YOLODetect": "yolo",
    "YOLOWorldDetect": "world",
    "FasterRCNNDetect": "torch",
    "Detectron2FasterRCNNDetect": "torch",
    "MMDetRTMDetDetect": "mmdet",
    "TorchTinyYOLOV2Detect": "torch",
    "KerasTinyYOLOV2Detect": "keras_dense",
    "PaddlePPYOLOEDetect": "paddle",
    "TensorFlowSSDMobileNetV2Detect": "tensorflow",
    "RFDETRDetect": "rfdetr",
    "SuperGradientsYOLONASDetect": "supergradients",
    "DFineDetect": "keras",
    "KerasHubRetinaNetDetect": "keras",
    "KerasCVYOLOV8Detect": "keras",
    "DETRDetect": "detr",
    "GroundingDinoDetect": "grounded",
    "Florence2Detect": "florence",
    "LocateAnythingDetect": "locate",
}
_LOADING = [
    "weights",
    "device",
    "dtype",
    "torch_dtype",
    "device_map",
    "low_cpu_mem_usage",
    "cache_dir",
    "revision",
    "local_files_only",
    "trust_remote_code",
    "token",
    "use_auth_token",
]


@dataclass
class NativeBatch:
    call: object
    convert: object
    boundary: str


def complete_native(value):
    # Iterators must finish inside timing rather than measure generator creation.
    return list(value) if isinstance(value, Iterator) else value


class NativeAdapter:
    def __init__(self, detector):
        self.detector = detector
        self.kind = next(
            (
                ADAPTERS[cls.__name__]
                for cls in type(detector).__mro__
                if cls.__name__ in ADAPTERS
            ),
            None,
        )
        if self.kind is None:
            raise ValueError(
                "Representative raw comparison needs a native adapter for this custom detector family"
            )

    def scope(self):
        m, kind = self.detector, self.kind
        if kind in ("keras", "keras_dense"):
            return m.input_hook.inference_context(m.model)
        if kind in ("detr", "grounded", "florence", "locate"):
            device, dtype = m.input_hook.model_device_dtype(m.model)
            return m.input_hook.inference_context(device, dtype)
        if kind == "paddle":
            import paddle

            return paddle.no_grad()
        if kind == "tensorflow":
            device = m.metadata.get("model", {}).get("device")
            if device is None:
                return nullcontext()
            import tensorflow as tf

            return tf.device(str(device).replace("cuda", "gpu", 1))
        import torch

        return torch.inference_mode()

    def prepare(self, images, prompt, trace):
        m, kind = self.detector, self.kind
        post = dict(m.metadata.get("post", {}))
        if kind == "detr":
            return self._detr(images, prompt, trace, post)
        if kind == "grounded":
            return self._grounded(images, prompt, trace, post)
        if kind == "florence":
            return self._florence(images, prompt, trace)
        if kind == "locate":
            return self._locate(images, prompt, trace)
        with trace.measure("preprocess"):
            defaults = (
                dict(enumerate(m.metadata["model"].get("default_classes", [])))
                if kind == "world"
                else m.names
            )
            names, classes = m.prompt_hook.prepare(prompt, names=defaults)
        if kind in ("yolo", "world"):
            options = utils.exclude_keys(
                m.metadata["model"], [*_LOADING, "classes", "default_classes"]
            )
            options.update(utils.exclude_keys(post, ["threshold", "iou", "conf"]))
            options.update(
                conf=float(post.get("threshold", 0.25)),
                iou=float(post.get("iou", 0.7)),
                verbose=False,
            )
            if kind == "world":
                if not classes:
                    raise ValueError(
                        "YOLO-World checkpoint has no default vocabulary; provide a prompt"
                    )
                if list(m.model.names.values()) != classes:
                    trace.call("preprocess", m.model.set_classes, classes)
            else:
                configured = m.metadata["model"].get("classes")
                if classes is not None or configured is not None:
                    options["classes"] = classes if classes is not None else configured
                names = m.names

            def call():
                return trace.call(
                    "native_call",
                    lambda: complete_native(m.model.predict(source=images, **options)),
                )

            return NativeBatch(
                call,
                lambda raw: trace.call(
                    "output_conversion",
                    m.output_hook,
                    images,
                    raw,
                    names=names,
                    metadata={"prompt": prompt, **post},
                ),
                "native predict includes library preprocessing and NMS",
            )
        if kind in ("rfdetr", "supergradients"):
            options = dict(post)
            if kind == "supergradients":
                options["conf"] = options.pop("threshold", 0.25)
            return NativeBatch(
                lambda: trace.call(
                    "native_call",
                    lambda: complete_native(m.model.predict(images, **options)),
                ),
                lambda raw: trace.call(
                    "output_conversion",
                    m.output_hook,
                    images,
                    raw,
                    names=m.names,
                    metadata={"prompt": prompt, **post},
                ),
                "native predict includes library processor and postprocessor",
            )
        if kind == "keras":
            return self._keras(images, trace, post)
        with self.scope():
            transformed = trace.call("preprocess", m.transform_hook, images)
            if kind == "mmdet" or kind in ("tensorflow", "keras_dense"):
                inputs = trace.call("transfer", m.input_hook, transformed)
            else:
                inputs = trace.call(
                    "transfer", m.input_hook, transformed, model=m.model
                )

        def call():
            with self.scope():
                if kind == "mmdet":
                    return trace.call("native_call", m.model.test_step, inputs)
                if kind == "tensorflow":
                    return trace.call("native_call", m.signature, **inputs)
                if kind == "keras_dense":
                    return trace.call("native_call", m.model, inputs, training=False)
                return trace.call("native_call", m.model, inputs)

        options = {"names": m.names, "metadata": {"prompt": prompt, **post}}
        if kind == "tensorflow":
            options["image_sizes"] = [source_size(image) for image in images]
        return NativeBatch(
            call,
            lambda raw: trace.call(
                "output_conversion", m.output_hook, images, raw, **options
            ),
            "native model/signature call; graph-internal preprocessing/postprocessing remain integrated",
        )

    def _detr(self, images, prompt, trace, post):
        m = self.detector
        with trace.measure("preprocess"):
            m.prompt_hook(prompt, names=m.names)
            inputs = m.processor(
                images=images, return_tensors="pt", **m.metadata["processor"]
            )
        device, dtype = m.input_hook.model_device_dtype(m.model)
        inputs = trace.call(
            "transfer", m.input_hook, inputs, device=device, dtype=dtype
        )

        def call():
            with self.scope():
                raw = trace.call("native_call", m.model, **inputs)
                return trace.call(
                    "native_postprocess", m.processor.post_process_object_detection,
                    raw, target_sizes=[image.size[::-1] for image in images], **post,
                )

        def convert(predictions):
            return trace.call(
                "output_conversion", m.output_hook, images, predictions,
                names=m.names, metadata={"prompt": prompt, **post},
            )

        return NativeBatch(
            call, convert,
            "transformer forward and native DETR postprocessing; conversion reported separately",
        )

    def _keras(self, images, trace, post):
        m = self.detector
        groups = defaultdict(list)
        for index, image in enumerate(images):
            groups[source_size(image)].append((index, image))
        contexts = []
        with self.scope():
            for size, items in groups.items():
                indices, batch = zip(*items)
                inputs = trace.call("transfer", m.input_hook, batch)
                prepared, converter = trace.call(
                    "preprocess", m._prepare_inputs, inputs
                )
                contexts.append((indices, batch, prepared, converter, size))

        def call():
            outputs = []
            with self.scope():
                for _, _, inputs, _, _ in contexts:
                    outputs.append(
                        trace.call("native_call", m.model, inputs, training=False)
                    )
            return outputs[0] if len(outputs) == 1 else outputs

        def convert(raw):
            parts = [raw] if len(contexts) == 1 else raw
            frames = [None] * len(images)
            decoder = m.model.prediction_decoder
            previous = decoder.confidence_threshold, decoder.iou_threshold
            try:
                decoder.confidence_threshold = float(post.get("threshold", 0.25))
                decoder.iou_threshold = float(post.get("iou", 0.5))
                with self.scope():
                    for part, (indices, batch, prepared, converter, size) in zip(
                        parts, contexts, strict=True
                    ):
                        decoded = trace.call(
                            "native_postprocess",
                            m.model.decode_predictions,
                            part,
                            prepared,
                        )
                        output = trace.call(
                            "output_conversion",
                            m.output_hook,
                            batch,
                            decoded,
                            names=m.names,
                            metadata=post,
                            box_format=(
                                m.model.bounding_box_format
                                if hasattr(m.model, "bounding_box_format")
                                else decoder.bounding_box_format
                            ),
                            image_sizes=[size] * len(batch),
                            image_converter=converter,
                        )
                        for index, frame in zip(indices, output, strict=True):
                            frames[index] = frame
            finally:
                decoder.confidence_threshold, decoder.iou_threshold = previous
            return frames

        return NativeBatch(
            call,
            convert,
            "Keras call excludes model-owned decode_predictions, reported separately",
        )

    def _grounded(self, images, prompt, trace, post):
        m = self.detector
        with trace.measure("preprocess"):
            names, text = m.prompt_hook.prepare(prompt)
            inputs = m.processor(
                images=images,
                text=[text] * len(images),
                return_tensors="pt",
                **utils.exclude_keys(
                    m.metadata["processor"], ["threshold", "text_threshold"]
                ),
            )
        device, dtype = m.input_hook.model_device_dtype(m.model)
        inputs = trace.call(
            "transfer", m.input_hook, inputs, device=device, dtype=dtype
        )
        options = utils.exclude_keys(m.metadata["model"], _LOADING)

        def call():
            with self.scope():
                return trace.call("native_call", m.model, **inputs, **options)

        def convert(raw):
            target_device = getattr(getattr(raw, "logits", None), "device", device)
            ids = m.input_hook.sync(inputs.get("input_ids"), target_device)
            predictions = trace.call(
                "native_postprocess",
                m.processor.post_process_grounded_object_detection,
                outputs=raw,
                input_ids=ids,
                threshold=float(post.get("threshold", 0.25)),
                text_threshold=float(post.get("text_threshold", 0.3)),
                target_sizes=[image.size[::-1] for image in images],
                **utils.exclude_keys(
                    post, ["threshold", "text_threshold", "target_sizes"]
                ),
            )
            return trace.call(
                "output_conversion",
                m.output_hook,
                images,
                predictions,
                names=names,
                metadata={"prompt": list(names.values()), **post},
            )

        return NativeBatch(
            call,
            convert,
            "transformer forward; grounded processor postprocessing reported separately",
        )

    def _florence(self, images, prompt, trace):
        m = self.detector
        with trace.measure("preprocess"):
            task, text = m.prompt_hook(prompt)
            if task not in {
                "<OD>",
                "<DENSE_REGION_CAPTION>",
                "<CAPTION_TO_PHRASE_GROUNDING>",
            }:
                raise ValueError(
                    "Representative Florence evaluation requires a box-and-label task"
                )
            inputs = m.processor(
                images=images,
                text=[task + (text or "")] * len(images),
                return_tensors="pt",
            )
        device, dtype = m.input_hook.model_device_dtype(m.model)
        inputs = trace.call(
            "transfer", m.input_hook, inputs, device=device, dtype=dtype
        )

        def call():
            with self.scope():
                return trace.call(
                    "native_call",
                    m.model.generate,
                    **inputs,
                    **m.metadata["generation"],
                )

        def convert(raw):
            sequences = raw.sequences if hasattr(raw, "sequences") else raw
            texts = trace.call(
                "native_postprocess",
                m.processor.batch_decode,
                sequences,
                skip_special_tokens=False,
            )
            parsed = [
                trace.call(
                    "native_postprocess",
                    m.processor.post_process_generation,
                    text,
                    task=task,
                    image_size=source_size(image),
                )
                for text, image in zip(texts, images, strict=True)
            ]
            return trace.call(
                "output_conversion",
                m.output_hook,
                images,
                parsed,
                task=task,
                metadata={"task": task, "confidence_available": False},
            )

        return NativeBatch(
            call, convert, "native generation; token/box decoding reported separately"
        )

    def _locate(self, images, prompt, trace):
        m = self.detector
        with trace.measure("preprocess"):
            names, labels = m.prompt_hook.prepare(prompt)
        device, dtype = m.input_hook.model_device_dtype(m.model)
        contexts = []
        for image in images:
            row = []
            for label in labels:
                with trace.measure("preprocess"):
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image},
                                {"type": "text", "text": m.prompt_hook.format(label)},
                            ],
                        }
                    ]
                    text = m.processor.py_apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    pictures, videos = m.processor.process_vision_info(messages)
                    inputs = m.processor(
                        text=[text], images=pictures, videos=videos, return_tensors="pt"
                    )
                inputs = trace.call(
                    "transfer", m.input_hook, inputs, device=device, dtype=dtype
                )
                row.append(inputs)
            contexts.append(row)

        def call():
            result = []
            with self.scope():
                for row in contexts:
                    answers = []
                    for inputs in row:
                        answers.append(
                            trace.call(
                                "native_call",
                                m.model.generate,
                                pixel_values=inputs["pixel_values"],
                                input_ids=inputs["input_ids"],
                                attention_mask=inputs["attention_mask"],
                                image_grid_hws=inputs.get("image_grid_hws"),
                                tokenizer=m.tokenizer,
                                use_cache=True,
                                verbose=False,
                                **m.metadata["generation"],
                            )
                        )
                    result.append(answers)
            return result

        return NativeBatch(
            call,
            lambda raw: trace.call(
                "output_conversion",
                m.output_hook,
                images,
                raw,
                names=names,
                image_sizes=[image.size for image in images],
                metadata={
                    "prompt": labels,
                    "revision": m._revision,
                    "generation": m.metadata["generation"],
                },
            ),
            "native per-image/per-query generation; box-token interpretation is output conversion",
        )
