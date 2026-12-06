"""Remembered inference, immutable provenance, streaming and benchmark isolation."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from threading import current_thread
from types import SimpleNamespace
import importlib.util
import tempfile
import time
import unittest
from unittest.mock import Mock, call, patch

from PIL import Image
import numpy as np

from klygo import files, models
from klygo.models.detection import results as outputs

_HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None
if _HAS_ULTRALYTICS:
    from klygo.models.detection.detectors.ultralytics_yolo import YOLODetect
    from klygo.models.detection.detectors.ultralytics_yolo_world import YOLOWorldDetect
else:
    YOLODetect = None
    YOLOWorldDetect = None


def definition(backend="Custom"):
    return {"model_id": "test-model", "backend": backend,
            "flags": {"model": False, "post": True},
            "priority": {"post": ["threshold", "iou"]},
            "model": {}, "post": {"threshold": .25, "iou": .5}}


class RecordingDetector(models.Detector):
    def __init__(self):
        super().__init__(definition())
        self.calls = []
        self.fail_at = None

    def forward(self, images, prompt=None):
        self.calls.append((deepcopy(prompt), deepcopy(dict(self.metadata))))
        if self.fail_at == len(self.calls):
            raise RuntimeError("intentional inference failure")
        labels = prompt or ["default"]
        names = dict(enumerate(labels))
        return outputs.build_detections(images, [
            {"boxes": [[1, 2, 4, 5]], "scores": [.8], "labels": [labels[0]], "class_ids": [0]}
            for _ in images], names=names)


class FakeYOLO:
    def __init__(self, model_id):
        self.names = {0: "person", 1: "car"}
        self.changes = []
        self.options = []
        self.sources = []
        self.fail = False

    def set_classes(self, names):
        self.changes.append(list(names))
        self.names = dict(enumerate(names))

    def __call__(self, images, **kwargs):
        self.options.append(deepcopy(kwargs))
        if self.fail:
            raise RuntimeError("native inference failed")
        return [SimpleNamespace(boxes=[], names=deepcopy(self.names)) for _ in images]

    def predict(self, source, stream=False, **kwargs):
        self.sources.append(source)
        self.options.append(deepcopy(kwargs))
        if self.fail:
            raise RuntimeError("native inference failed")
        sources = list(source) if isinstance(source, (list, tuple)) else [source]

        def results():
            for image in sources:
                array = np.asarray(image) if isinstance(image, Image.Image) else np.zeros((12, 12, 3), dtype=np.uint8)
                yield SimpleNamespace(
                    boxes=[],
                    names=deepcopy(self.names),
                    orig_img=array,
                    path=None,
                    speed={"inference": 2.0},
                )

        return results() if stream else list(results())


class TestPredictionLifecycle(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (20, 20))
        self.model = RecordingDetector()

    def test_remember_clear_reset_and_callable(self):
        first = self.model(self.image, prompt=["dog"], threshold=.5, verbose=False)
        second = self.model.predict(self.image, verbose=False)
        self.assertEqual(second[0].metadata["prompt"], ["dog"])
        self.assertEqual(second[0].metadata["threshold"], .5)
        self.model(self.image, threshold=.7, verbose=False)
        self.assertEqual(self.model.predict_config["prompt"], ["dog"])
        self.assertEqual(self.model.predict_config["threshold"], .7)
        self.assertEqual(first[0].metadata["threshold"], .5)
        self.model(self.image, prompt=None, verbose=False)
        self.assertIsNone(self.model.predict_config["prompt"])

    def test_nested_snapshot_and_execution_controls(self):
        self.model(self.image, prompt=["dog"], post_options={"values": [1]}, verbose=False,
                   batch=2, workers=1, prefetch=1, vid_stride=2, max_frames=1)
        saved = self.model.predict_config
        saved["prompt"].append("cat")
        saved["post_options"]["values"].append(2)
        self.assertEqual(self.model.predict_config["post_options"], {"values": [1]})
        self.assertEqual(self.model.predict_config["prompt"], ["dog"])
        for key in ("source", "verbose", "batch", "workers", "prefetch",
                    "vid_stride", "max_frames", "stream"):
            self.assertNotIn(key, self.model.predict_config)

    def test_array_configuration_comparison_is_unambiguous(self):
        self.model.settings["post"]["anchors"] = np.array([1, 2])
        self.model(
            self.image,
            post_anchors=np.array([1, 2]),
            verbose=False,
        )
        np.testing.assert_array_equal(
            self.model.predict_config["post_anchors"],
            np.array([1, 2]),
        )

    def test_validation_and_failure_leave_state_unchanged(self):
        self.model(self.image, prompt="dog", threshold=.6, verbose=False)
        before = self.model.predict_config
        for kwargs in ({"prompt": ["cat"], "threshold": 2}, {"prompt": [3]}, {"prompt": []},
                       {"prompt": " "}, {"prompt": True}, {"threshold": float("nan")},
                       {"iou": -.1}, {"threshold": True}, {"batch": 0}, {"batch": True},
                       {"workers": -1}, {"workers": True}, {"prefetch": -1}, {"prefetch": True},
                       {"vid_stride": -1}, {"max_frames": 0}, {"stream": 1}, {"verbose": 1},
                       {"unknown": 4}, {"post_verbose": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                self.model(self.image, **kwargs)
            self.assertEqual(self.model.predict_config, before)
        self.model.fail_at = len(self.model.calls) + 1
        with self.assertRaises(RuntimeError):
            self.model(self.image, prompt="cat", threshold=.9)
        self.assertEqual(self.model.predict_config, before)

    def test_stream_captures_snapshot_at_creation(self):
        calls_before = len(self.model.calls)
        stream = self.model([self.image] * 3, prompt="old", threshold=.4, stream=True, batch=2, verbose=False)
        self.assertIsInstance(stream, outputs.Detections)
        self.assertTrue(stream.is_stream)
        self.assertEqual(len(self.model.calls), calls_before)
        self.model(self.image, prompt="new", threshold=.8, verbose=False)
        frames = list(stream)
        self.assertEqual([frame.metadata["prompt"] for frame in frames], [["old"]] * 3)
        self.assertEqual([frame.metadata["threshold"] for frame in frames], [.4] * 3)
        self.assertEqual(self.model.predict_config["prompt"], ["new"])
        self.assertEqual(self.model.names, {})

    def test_predict_prefetches_decode_and_preserves_order(self):
        from klygo.models.detection import base

        threads = []
        original = base._materialize_model_image

        def record(image, input_format="pil"):
            threads.append(current_thread().name)
            time.sleep(0.01)
            return original(image, input_format=input_format)

        with patch.object(base, "_materialize_model_image", side_effect=record):
            result = self.model(
                [self.image] * 5,
                batch=2,
                workers=4,
                prefetch=2,
                verbose=False,
            )
        self.assertEqual([frame.frame_index for frame in result], list(range(5)))
        self.assertTrue(any(name.startswith("klygo-decode") for name in threads))
        self.assertGreater(len(set(threads)), 1)

    def test_predict_can_return_packed_materialized_results(self):
        result = self.model.predict(
            [self.image] * 4,
            packed=True,
            batch=2,
            verbose=False,
        )
        self.assertTrue(result.is_packed)
        self.assertEqual(len(result), 4)
        self.assertEqual(result.total_objects, 4)
        with self.assertRaisesRegex(ValueError, "packed=True requires a materialized managed result"):
            self.model.predict(self.image, stream=True, packed=True)
        with self.assertRaisesRegex(ValueError, "packed=True requires a materialized managed result"):
            self.model.predict(self.image, native=True, packed=True)

    def test_multi_image_source_is_not_mislabeled_as_video(self):
        result = self.model.predict([self.image, self.image], verbose=False)
        self.assertEqual(result.metadata["source_type"], "frames")

    def test_benchmark_is_scoped_and_reports_actual_sample_size(self):
        self.model(self.image, prompt="dog", threshold=.6, verbose=False)
        before = deepcopy(self.model.predict_config)
        names = deepcopy(self.model.names)
        report = self.model.benchmark([self.image] * 2, threshold=.8, iterations=3, warmup=1)
        self.assertEqual(report["images_per_iteration"], 2)
        self.assertEqual(report["predict_config"]["threshold"], .8)
        self.assertIn("media resolution excluded", report["measurement_scope"])
        self.assertTrue(all(call[1]["post"]["threshold"] == .8 for call in self.model.calls[-4:]))
        self.assertEqual(self.model.predict_config, before)
        self.assertEqual(self.model.names, names)
        self.model.fail_at = len(self.model.calls) + 1
        with self.assertRaises(RuntimeError):
            self.model.benchmark(self.image, prompt="cat", warmup=1, iterations=1)
        self.assertEqual(self.model.predict_config, before)
        self.assertEqual(self.model.names, names)

    def test_benchmark_waits_for_warmup_and_pending_inference(self):
        clock = [0.0]
        pending = [0.0]
        events = []
        def infer(*args):
            events.append("infer")
            pending[0] += 0.004
        def synchronize():
            events.append("sync")
            clock[0] += pending[0]
            pending[0] = 0.0
        with patch.object(self.model, "_infer_batch", side_effect=infer), patch(
            "klygo.models.utils._benchmark_runtime", return_value=("custom", synchronize)
        ), patch("klygo.models.detection.base.time.perf_counter", side_effect=lambda: clock[0]):
            report = self.model.benchmark(self.image, iterations=2, warmup=1)
        self.assertEqual(events, ["sync", "infer", "sync"] * 3)
        self.assertEqual(report["latency_avg_ms"], 4.0)
        self.assertEqual(report["latency_p95_ms"], 4.0)
        self.assertEqual(report["fps"], 250.0)
        self.assertEqual(report["load_options"], {"device": None, "dtype": None, "device_map": None})

    def test_benchmark_synchronizes_after_failure_and_keeps_configuration(self):
        before = deepcopy(self.model.predict_config)
        with patch.object(self.model, "_infer_batch", side_effect=RuntimeError("inference failed")), patch(
            "klygo.models.utils._benchmark_runtime", return_value=("custom", Mock())
        ) as runtime, self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.model.benchmark(self.image, iterations=1, warmup=0, threshold=.8)
        self.assertEqual(runtime.return_value[1].call_count, 2)
        self.assertEqual(self.model.predict_config, before)

    def test_benchmark_native_fences_use_actual_types_even_with_both_engines_loaded(self):
        from klygo.models import utils
        class TorchModel: pass
        class KerasModel(TorchModel): pass
        class TFModel: pass
        place = SimpleNamespace(is_cpu_place=lambda: False)
        class PaddleModel:
            def parameters(self):
                return [SimpleNamespace(place=place)]
        cuda = SimpleNamespace(is_initialized=Mock(return_value=True), device_count=lambda: 2, synchronize=Mock())
        torch = SimpleNamespace(nn=SimpleNamespace(Module=TorchModel), cuda=cuda, backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
        tf_sync, paddle_sync = Mock(), Mock()
        tensorflow = SimpleNamespace(Module=TFModel, test=SimpleNamespace(experimental=SimpleNamespace(sync_devices=tf_sync)))
        paddle = SimpleNamespace(nn=SimpleNamespace(Layer=PaddleModel), device=SimpleNamespace(synchronize=paddle_sync))
        engine = Mock(return_value="tensorflow")
        keras = SimpleNamespace(Model=KerasModel, backend=SimpleNamespace(backend=engine))
        with patch.dict("sys.modules", {"torch": torch, "keras": keras, "tensorflow": tensorflow, "paddle": paddle}):
            kind, sync = utils._benchmark_runtime(TorchModel())
            self.assertEqual(kind, "torch")
            sync()
            self.assertEqual(cuda.synchronize.call_args_list, [call(0), call(1)])
            kind, sync = utils._benchmark_runtime(KerasModel())
            self.assertEqual(kind, "keras-tensorflow")
            sync()
            self.assertEqual(cuda.synchronize.call_count, 2)
            engine.return_value = "torch"
            kind, sync = utils._benchmark_runtime(KerasModel())
            self.assertEqual(kind, "keras-torch")
            sync()
            kind, sync = utils._benchmark_runtime(TFModel())
            self.assertEqual(kind, "tensorflow")
            sync()
            kind, sync = utils._benchmark_runtime(PaddleModel())
            self.assertEqual(kind, "paddle")
            sync()
        self.assertEqual(tf_sync.call_count, 2)
        paddle_sync.assert_called_once_with(place)

    def test_benchmark_recognizes_nested_torch_and_handles_cycles(self):
        import torch
        from klygo.models import utils
        native = torch.nn.Linear(1, 1)
        facade = SimpleNamespace(_native_model=SimpleNamespace(model=SimpleNamespace(model=None, inference_model=native)))
        self.assertEqual(utils._benchmark_runtime(facade)[0], "torch")
        facade.model = facade
        self.assertEqual(utils._benchmark_runtime(facade)[0], "torch")
        cycle = SimpleNamespace()
        cycle.model = cycle
        kind, sync = utils._benchmark_runtime(cycle)
        self.assertEqual(kind, "custom")
        sync()

    def test_benchmark_rejects_invalid_counts_and_stream_controls(self):
        for kwargs in ({"iterations": 0}, {"iterations": True}, {"warmup": -1},
                       {"warmup": 1.5}, {"stream": True}, {"workers": 2},
                       {"prefetch": 2}, {"num_runs": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                self.model.benchmark(self.image, **kwargs)

    def test_benchmark_runtime_choices_delegate_without_changing_instance(self):
        before = deepcopy(self.model.predict_config)
        for choice in ({"device": "cpu"}, {"dtype": "float16"}, {"device_map": "auto"}):
            with self.subTest(choice=choice), patch(
                "klygo.models.benchmark.benchmark", return_value={"cases": []}
            ) as run:
                report = self.model.benchmark(self.image, verbose=False, **choice)
                self.assertEqual(report, {"cases": []})
                for key, value in choice.items():
                    self.assertEqual(run.call_args.kwargs[key], value)
        self.assertEqual(self.model.predict_config, before)
        self.assertEqual(self.model.calls, [])

    def test_runtime_requests_are_private_and_metadata_is_available(self):
        self.assertIsNone(self.model.metadata.get("model", {}).get("device"))
        self.assertIsNone(self.model.metadata.get("model", {}).get("dtype"))
        self.assertIsNone(self.model.metadata.get("model", {}).get("device_map"))
        self.assertFalse(hasattr(self.model, "device"))
        self.assertFalse(hasattr(self.model, "dtype"))
        info = self.model.info()
        self.assertIn("predict_config", info)
        self.assertNotIn("device", info)
        self.assertNotIn("dtype", info)

    def test_forward_count_validation(self):
        with patch.object(self.model, "forward", return_value=[]), self.assertRaisesRegex(ValueError, "exactly one"):
            self.model(self.image, prompt="dog")
        self.assertIsNone(self.model.predict_config["prompt"])

    def test_native_changes_do_not_update_load_requests(self):
        import torch

        self.model.model = torch.nn.Linear(2, 2)
        self.model.model.to(dtype=torch.float64)
        self.assertIsNone(self.model.metadata.get("model", {}).get("dtype"))
        self.assertEqual(next(self.model.model.parameters()).dtype, torch.float64)
        self.assertNotIn("dtype", self.model.benchmark(self.image, iterations=1, warmup=0))
        self.model.model.to(device="meta", dtype=torch.float16)
        self.assertIsNone(self.model.metadata.get("model", {}).get("device"))
        self.assertIsNone(self.model.metadata.get("model", {}).get("dtype"))

    def test_stride_preserves_source_positions_with_batches_and_streams(self):
        for stream in (False, True):
            result = self.model([self.image] * 8, vid_stride=2, batch=2, stream=stream, verbose=False)
            self.assertEqual([frame.frame_index for frame in result], [0, 2, 4, 6])

    def test_reused_backend_objects_do_not_rewrite_previous_results(self):
        shared = outputs.Detection([], image_size=self.image.size, source=self.image,
                                          metadata={"nested": {"values": [1]}})
        with patch.object(self.model, "forward", return_value=[shared]):
            first = self.model(self.image, prompt="dog", threshold=.4, verbose=False)
            self.model(self.image, prompt="cat", threshold=.7, verbose=False)
            shared.metadata["nested"]["values"].append(2)
        self.assertEqual(first[0].metadata["prompt"], ["dog"])
        self.assertEqual(first[0].metadata["threshold"], .4)
        self.assertEqual(first[0].metadata["nested"], {"values": [1]})

    def test_loading_credentials_are_excluded_from_inference_provenance(self):
        self.model.settings["model"]["token"] = "unit-test-secret"
        result = self.model(self.image, verbose=False)
        self.assertNotIn("unit-test-secret", repr(result[0].metadata))
        self.assertNotIn("unit-test-secret", repr(self.model.predict_config))


class TestWrapperLifecycle(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (12, 12))

    def wrapper(self, cls):
        if cls is None:
            self.skipTest("ultralytics extra not installed")
        target = (
            "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorld"
            if cls is YOLOWorldDetect
            else "klygo.models.detection.detectors.ultralytics_yolo.YOLO"
        )
        with patch(target, FakeYOLO):
            metadata = definition("Ultralytics")
            metadata["model"] = {"device": None, "dtype": None}
            return cls(metadata)

    def test_fixed_vocabulary_filter_reuse_clear_and_unknown_label(self):
        model = self.wrapper(YOLODetect)
        model.settings["model"]["classes"] = [0]
        model(self.image, prompt="car", threshold=.4, verbose=False)
        model(self.image, verbose=False)
        self.assertEqual(model.model.options[-1]["classes"], [1])
        model(self.image, prompt=None, verbose=False)
        self.assertEqual(model.model.options[-1]["classes"], [0])
        with self.assertRaisesRegex(ValueError, "Unknown class labels/IDs"):
            model(self.image, prompt="dog")
        self.assertEqual(model.names, {0: "person", 1: "car"})

    def test_managed_yolo_exposes_priority_and_prefixed_groups_to_forward(self):
        model = self.wrapper(YOLODetect)

        model.predict(
            self.image,
            threshold=0.4,
            post_agnostic_nms=True,
            verbose=False,
        )

        self.assertEqual(model.model.options[-1]["conf"], 0.4)
        self.assertTrue(model.model.options[-1]["agnostic_nms"])

    def test_native_yolo_routes_backend_options_and_returns_native_results(self):
        model = self.wrapper(YOLODetect)
        model.settings["model"]["nms"] = True
        model.settings["post"]["extra_post_param"] = 999
        with self.assertRaisesRegex(ValueError, "packed=True requires a materialized managed result"):
            model.predict([self.image], native=True, packed=True, verbose=False)

        result = model.predict(
            [self.image, self.image],
            native=True,
            threshold=0.4,
            iou=0.6,
            verbose=False,
        )

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(model.model.options[-1]["conf"], 0.4)
        self.assertEqual(model.model.options[-1]["iou"], 0.6)
        self.assertTrue(model.model.options[-1]["nms"])
        self.assertEqual(model.model.options[-1]["extra_post_param"], 999)

    def test_native_yolo_preserves_folder_source_type(self):
        model = self.wrapper(YOLODetect)
        with tempfile.TemporaryDirectory() as temporary:
            folder = files.path(temporary)
            result = model.predict(folder, native=True, verbose=False)
        self.assertIsInstance(result, list)
        self.assertEqual(model.model.sources[-1], folder)

    def test_native_yolo_validates_controls_and_rejects_stream(self):
        model = self.wrapper(YOLODetect)
        with self.assertRaisesRegex(ValueError, "stream is unavailable in native mode"):
            model.predict(
                [self.image, self.image],
                native=True,
                stream=True,
                verbose=False,
            )

        with self.assertRaisesRegex(ValueError, "workers and prefetch"):
            model.predict(self.image, native=True, workers=2)
        with self.assertRaisesRegex(ValueError, "unavailable in native mode"):
            model.predict(self.image, native=True, batch=2)
        with self.assertRaisesRegex(ValueError, "unavailable in native mode"):
            model.predict(self.image, native=True, vid_stride=2)
        with self.assertRaisesRegex(ValueError, "unavailable in native mode"):
            model.predict(self.image, native=True, max_frames=2)
        with self.assertRaisesRegex(ValueError, "neither a priority parameter"):
            model.predict(self.image, native=True, conf=0.4)
        with self.assertRaisesRegex(ValueError, "neither a priority parameter"):
            model.predict(self.image, native=True, native_conf=0.4)
        prompted = model.predict(
            self.image,
            native=True,
            prompt="car",
            verbose=False,
        )
        self.assertIsInstance(prompted, list)
        self.assertEqual(model.model.options[-1]["classes"], [1])

    def test_native_is_supported_by_all_detector_subclasses(self):
        model = RecordingDetector()
        result = model.predict(self.image, native=True, verbose=False)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)

    def test_generic_native_uses_in_memory_inputs_without_media_resolution(self):
        model = RecordingDetector()

        with patch("klygo.models.detection.base.utils.resolve_images") as resolve_images:
            result = model.predict(
                [self.image, self.image],
                native=True,
                verbose=False,
            )

        resolve_images.assert_not_called()
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(model.calls), 1)

    def test_generic_native_rejects_managed_sources_and_controls(self):
        model = RecordingDetector()

        with self.assertRaisesRegex(TypeError, "in-memory native inputs"):
            model.predict("video.mp4", native=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "workers and prefetch"):
            model.predict(self.image, native=True, workers=2, verbose=False)
        with self.assertRaisesRegex(ValueError, "batch"):
            model.predict(self.image, native=True, batch=2, verbose=False)

    def test_world_changes_only_once_and_restores_native_state(self):
        model = self.wrapper(YOLOWorldDetect)
        model([self.image] * 3, prompt=["dog", "cat"], verbose=False)
        model(self.image, verbose=False)
        self.assertEqual(model.model.changes, [["dog", "cat"]])
        before = model.predict_config
        model.benchmark(self.image, prompt="bird", iterations=2, warmup=1)
        self.assertEqual(model.predict_config, before)
        self.assertEqual(model.model.names, {0: "dog", 1: "cat"})
        self.assertEqual(model.model.changes[-2:], [["bird"], ["dog", "cat"]])
        model.model.fail = True
        with self.assertRaises(RuntimeError):
            model.benchmark(self.image, prompt="fish", iterations=1, warmup=0)
        self.assertEqual(model.model.names, {0: "dog", 1: "cat"})
        model.model.fail = False
        model(self.image, prompt=None, verbose=False)
        self.assertEqual(model.model.names, {0: "person", 1: "car"})

    def test_fixed_yolo_old_stream_preserves_current_prompt_names(self):
        model = self.wrapper(YOLODetect)
        stream = model([self.image] * 2, prompt=1, stream=True, verbose=False)
        self.assertEqual(model.names, {0: "person", 1: "car"})
        model(self.image, prompt="person", verbose=False)
        for frame in stream:
            self.assertEqual(frame.metadata["prompt"], [1])
            self.assertEqual(model.names, {0: "person", 1: "car"})
        self.assertEqual({0: "person", 1: "car"}, {0: "person", 1: "car"})

    def test_world_old_stream_restores_new_vocabulary_between_batches(self):
        model = self.wrapper(YOLOWorldDetect)
        stream = model([self.image] * 2, prompt="dog", stream=True, verbose=False)
        model(self.image, prompt="cat", verbose=False)
        for frame in stream:
            self.assertEqual(frame.metadata["prompt"], ["dog"])
            self.assertEqual(model.model.names, {0: "dog"})
            self.assertEqual(model.predict_config["prompt"], ["cat"])

    def test_world_native_restores_new_vocabulary_per_call(self):
        model = self.wrapper(YOLOWorldDetect)
        with self.assertRaisesRegex(ValueError, "stream is unavailable in native mode"):
            model.predict(
                [self.image] * 2,
                prompt="dog",
                native=True,
                stream=True,
                verbose=False,
            )
        result = model.predict(
            [self.image] * 2,
            prompt="dog",
            native=True,
            verbose=False,
        )
        model(self.image, prompt="cat", verbose=False)
        self.assertIsInstance(result, list)
        for frame in result:
            self.assertEqual(frame.names, {0: "dog"})
        self.assertEqual(model.model.names, {0: "cat"})
        self.assertEqual(model.predict_config["prompt"], ["cat"])


if __name__ == "__main__":
    unittest.main()
