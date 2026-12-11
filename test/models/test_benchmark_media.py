"""No retained input copies; optional annotated outputs use public result saves."""

import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from klygo import files, models
from klygo.models.detection.results import Detections
from test.models import test_benchmark as fixtures


class NativeFPSOptionDetector(fixtures.BenchmarkDetector):
    def __init__(self, metadata):
        super().__init__(metadata=metadata)
        self.seen = []

    def forward(self, images, **kwargs):
        self.seen.append(self.metadata["predict"]["video_fps"])
        return super().forward(images, **kwargs)


class TestBenchmarkMedia(unittest.TestCase):
    setUp = fixtures.TestBenchmark.setUp

    def bench(self, root, **kwargs):
        return self.model.benchmark(
            source=self.images,
            video_source=self.video,
            preset="compatibility",
            save=root,
            verbose=False,
            **kwargs,
        )

    def assert_no_media(self, root):
        paths = files.find(root)
        self.assertFalse(
            any(
                files.extension(path).lower() in {".png", ".jpg", ".mp4", ".avi"}
                for path in paths
            ),
            paths,
        )

    def test_default_does_not_write_pixels_outside_source_contracts(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(
                Image.Image, "save", side_effect=AssertionError("unexpected image copy")
            ):
                report = self.bench(root, modules=["modes", "outputs"])
            self.assertTrue(report["passed"], report)
            self.assert_no_media(root)
            self.assertFalse(files.exists(files.path(root) / "inputs"))

    def test_supplied_and_failed_downloads_are_logged_before_worker_start(self):
        with tempfile.TemporaryDirectory() as root:
            root = files.path(root)
            with patch.object(fixtures.orchestrator, "_isolated", return_value={"status": "PASS"}):
                models.benchmark(
                    "candidate", source=self.images, video_source=self.video,
                    save=root / "supplied", verbose=False,
                )
            log = files.load(root / "supplied" / "benchmark.log", verbose=False)
            self.assertLess(log.index("supplied and verified"), log.index(" JOB "))
            with patch("klygo.files.download", side_effect=OSError("example download failure")):
                with self.assertRaisesRegex(OSError, "example download failure"):
                    models.benchmark(
                        "candidate", cache=False, save=root / "failed", verbose=False,
                    )
            log = files.load(root / "failed" / "benchmark.log", verbose=False)
            self.assertIn("downloading benchmark inputs", log)
            self.assertIn("example download failure", log)
            self.assertNotIn(" JOB ", log)

    def test_source_contracts_use_disposable_files_for_memory_inputs(self):
        saved = []
        original = Image.Image.save

        def saving(image, path, *args, **kwargs):
            saved.append(files.path(path))
            return original(image, path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as root:
            with patch.object(Image.Image, "save", autospec=True, side_effect=saving):
                report = self.bench(root, modules=["sources"])
            self.assertTrue(report["passed"], report)
            self.assertEqual(len(saved), 16)
            self.assertTrue(all(not files.is_within(path, root) for path in saved))
            self.assertTrue(all(not files.exists(path) for path in saved))
            self.assert_no_media(root)

    def test_source_directory_is_reused_without_saving_copies(self):
        with tempfile.TemporaryDirectory() as root:
            folder = files.path(root) / "originals"
            files.mkdir(folder)
            for i, image in enumerate(self.images):
                image.save(folder / f"{i:04}.png")
            before = {str(path): files.hash(path) for path in files.find(folder)}
            target = files.path(root) / "benchmark"
            with patch.object(
                Image.Image, "save", side_effect=AssertionError("unexpected input copy")
            ):
                report = self.model.benchmark(
                    source=folder,
                    video_source=self.video,
                    preset="compatibility",
                    modules=["sources"],
                    save=target,
                    verbose=False,
                )
            self.assertTrue(report["passed"], report)
            self.assert_no_media(target)
            self.assertEqual(
                before, {str(path): files.hash(path) for path in files.find(folder)}
            )

    def test_flag_saves_annotated_images_and_full_video_without_changing_inputs(self):
        original = np.asarray(self.images[0]).copy()
        video_hash = files.hash(self.video)
        with tempfile.TemporaryDirectory() as root:
            report = self.bench(root, modules=["outputs"], save_outputs=True)
            self.assertTrue(report["passed"], report)
            folder = files.path(root) / "outputs" / "images"
            images = files.find(folder)
            self.assertEqual(len(images), 16)
            with Image.open(images[0]) as annotated:
                self.assertFalse(np.array_equal(np.asarray(annotated), original))
            np.testing.assert_array_equal(np.asarray(self.images[0]), original)
            target = files.path(root) / "outputs" / "video.mp4"
            capture = cv2.VideoCapture(str(target))
            frames = 0
            try:
                self.assertTrue(capture.isOpened())
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 8, places=2)
                while capture.read()[0]:
                    frames += 1
            finally:
                capture.release()
            self.assertEqual(frames, 32)
            self.assertEqual(files.hash(self.video), video_hash)
            self.assertFalse(files.exists(files.path(root) / "inputs"))
            cases = {case["id"]: case for case in report["cases"]}
            self.assertEqual(
                cases["outputs/images_16"]["details"]["artifact"], "outputs/images"
            )
            self.assertEqual(
                cases["outputs/video_32"]["details"]["artifact"], "outputs/video.mp4"
            )

    def test_multiseed_defaults_keep_only_reports(self):
        with tempfile.TemporaryDirectory() as root:
            report = self.model.benchmark(
                source=self.images,
                preset=None,
                iterations=1,
                warmup=0,
                seed=[42, 123],
                save=root,
                verbose=False,
            )
            self.assertTrue(report["passed"], report)
            self.assertEqual(len(report["cases"]), 2)
            self.assert_no_media(root)

    def test_instance_worker_forwards_output_flag(self):
        with tempfile.TemporaryDirectory() as root:
            report = self.bench(
                root, modules=["outputs"], save_outputs=True, device="cpu", seed=42, timeout=30
            )
            self.assertTrue(report["passed"], report)
            folders = list((files.path(root) / "models").iterdir())
            self.assertEqual(len(folders), 1)
            self.assertEqual(len(files.find(folders[0] / "outputs" / "images")), 16)
            self.assertTrue(files.is_file(folders[0] / "outputs" / "video.mp4"))
            self.assertFalse(files.exists(folders[0] / "inputs"))

    def test_resume_reuses_completed_exports(self):
        with tempfile.TemporaryDirectory() as root:
            first = self.bench(root, modules=["outputs"], save_outputs=True)
            before = {
                str(path): files.hash(path)
                for path in files.find(files.path(root) / "outputs")
            }
            with (
                patch.object(
                    Detections,
                    "save_images",
                    side_effect=AssertionError("export repeated"),
                ),
                patch.object(
                    Detections,
                    "save_video",
                    side_effect=AssertionError("export repeated"),
                ),
            ):
                resumed = self.bench(
                    root, modules=["outputs"], save_outputs=True, resume=True
                )
            self.assertTrue(first["passed"], first)
            self.assertEqual(first["cases"], resumed["cases"])
            self.assertEqual(
                before,
                {
                    str(path): files.hash(path)
                    for path in files.find(files.path(root) / "outputs")
                },
            )

    def test_export_flag_validation_precedes_loading(self):
        for config in (
            {"save_outputs": "yes"},
            {"save_outputs": True, "preset": None},
            {"save_outputs": True, "modules": ["modes"]},
            {"save_outputs": True},
        ):
            with self.subTest(config=config):
                options = dict(
                    source=self.images, video_source=self.video, verbose=False
                )
                options.update(config)
                with self.assertRaises((TypeError, ValueError)):
                    models.benchmark("candidate", **options)
                options.setdefault("preset", "compatibility")
                with self.assertRaises((TypeError, ValueError)):
                    self.model.benchmark(**options)

    def test_temporary_inputs_are_removed_on_interruption(self):
        saved = []
        original = Image.Image.save

        def saving(image, path, *args, **kwargs):
            saved.append(files.path(path))
            return original(image, path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(Image.Image, "save", autospec=True, side_effect=saving),
                patch.object(self.model, "forward", side_effect=KeyboardInterrupt),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    self.bench(root, modules=["sources"])
            self.assertEqual(len(saved), 16)
            self.assertTrue(all(not files.exists(path) for path in saved))
            self.assert_no_media(root)

    def test_native_fps_option_is_preserved_without_exporting_media(self):
        metadata = self.model._metadata.to_dict()
        metadata["flags"]["predict"] = True
        metadata["predict"] = {"video_fps": None}
        metadata["priority"]["predict"] = ["video_fps"]
        model = NativeFPSOptionDetector(metadata)
        with tempfile.TemporaryDirectory() as root:
            native_option = 25.0
            with patch.object(
                Detections,
                "save_images",
                side_effect=AssertionError("unexpected export"),
            ):
                report = model.benchmark(
                    self.images,
                    video_source=self.video,
                    preset="compatibility",
                    modules=["outputs"],
                    save=files.path(root) / "reports",
                    video_fps=native_option,
                    verbose=False,
                )
            self.assertTrue(report["passed"], report)
            self.assertTrue(model.seen)
            self.assertTrue(all(value == native_option for value in model.seen))
            self.assert_no_media(root)

    def test_preprocessing_trace_reuses_arbitrary_directory_filename(self):
        with tempfile.TemporaryDirectory() as root:
            folder = files.path(root) / "originals"
            files.mkdir(folder)
            for i, image in enumerate(self.images):
                image.save(folder / f"frame_{i:02}.jpg")
            report = self.model.benchmark(
                source=folder,
                video_source=self.video,
                preset="compatibility",
                modules=["preprocessing"],
                save=files.path(root) / "benchmark",
                verbose=False,
            )
            self.assertTrue(report["passed"], report)

    def test_compatibility_accepts_arbitrary_image_and_video_counts(self):
        with tempfile.TemporaryDirectory() as root:
            folder = files.path(root) / "imgs"
            files.mkdir(folder)
            for i in range(4):
                self.images[i].save(folder / f"sample_{i}.jpg")
            video = files.path(root) / "clip_10f.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48)
            )
            for i in range(10):
                writer.write(np.full((48, 64, 3), i * 20, dtype=np.uint8))
            writer.release()
            report = self.model.benchmark(
                source=folder,
                video_source=video,
                preset="compatibility",
                modules=["outputs", "sources", "sampling", "preprocessing"],
                save=files.path(root) / "benchmark",
                verbose=False,
            )
            self.assertTrue(report["passed"], report)
            cases = {c["id"]: c for c in report["cases"]}
            self.assertEqual(cases["outputs/images_16"]["details"]["frames"], 4)
            self.assertEqual(cases["outputs/video_32"]["details"]["frames"], 10)
            self.assertEqual(cases["sampling/stride_2"]["details"]["frames"], 5)
            self.assertNotIn("payload", cases["outputs/images_16"]["details"])
            self.assertIn("payload_sha256", cases["outputs/images_16"]["details"])

    def test_native_stream_uses_base_pipeline_for_all_backends(self):
        with tempfile.TemporaryDirectory() as root:
            report = self.model.benchmark(
                source=self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["modes"],
                save=files.path(root) / "no_native_stream",
                verbose=False,
            )
            self.assertTrue(report["passed"], report)
            cases = {c["id"]: c for c in report["cases"]}
            self.assertNotIn("modes/native_stream", cases)
            self.assertEqual(cases["modes/r0n1s1p0"]["status"], "PASS")
            self.assertEqual(cases["modes/r1n0s0p0"]["status"], "PASS")
            self.assertEqual(cases["modes/r0n1s1p1"]["status"], "EXPECTED_ERROR")

    def test_compatibility_uses_default_inputs_when_source_and_video_omitted(self):
        with tempfile.TemporaryDirectory() as root:
            folder = files.path(root) / "images_16"
            files.mkdir(folder)
            for i in range(4):
                self.images[i].save(folder / f"{i:04d}.png")
            with patch(
                "klygo.models._benchmark._default_compatibility_inputs",
                return_value=(folder, self.video),
            ) as loader:
                report = self.model.benchmark(
                    preset="compatibility",
                    modules=["loading"],
                    save=files.path(root) / "default_inputs",
                    verbose=False,
                )
            loader.assert_called_once_with(cache=True, cache_dir=None, verbose=False)
            self.assertTrue(report["passed"], report)

    def test_compatibility_cache_redownloads_when_corrupted_or_disabled(self):
        from klygo import archive
        from klygo.models import _benchmark as bm

        with tempfile.TemporaryDirectory() as root:
            cache_root = files.path(root) / "cache"
            files.mkdir(cache_root)
            sample_zip = files.path(root) / "klygo-compatibility-inputs.zip"
            bundle = files.path(root) / "klygo-compatibility-inputs"
            files.mkdir(bundle / "images_16")
            for i in range(4):
                self.images[i].save(bundle / "images_16" / f"{i:04d}.png")
            files.copy(self.video, bundle / "video_32f.mp4", overwrite=True)
            archive.compress(bundle, sample_zip, overwrite=True, verbose=False)

            def fake_download(url, destination, verbose=True, **kwargs):
                files.mkdir(destination)
                dst = files.path(destination) / "klygo-compatibility-inputs.zip"
                files.copy(sample_zip, dst, overwrite=True)
                return None

            with patch.object(bm.files, "download", side_effect=fake_download) as dl:
                # 1st call downloads into a new UUIDv4 folder without creating any .json index file
                events = []
                imgs1, vid1 = bm._default_compatibility_inputs(
                    cache=True, cache_dir=cache_root, verbose=False, emit=events.append
                )
                self.assertIn("downloading benchmark inputs", events[0])
                self.assertIn("downloaded and verified", events[1])
                self.assertEqual(dl.call_count, 1)
                self.assertEqual(dl.call_args.kwargs["backend"], "http")
                self.assertFalse(files.exists(cache_root / "benchmark_cache.json"))
                # 2nd call reuses the exact cached folder without downloading
                imgs2, vid2 = bm._default_compatibility_inputs(
                    cache=True, cache_dir=cache_root, verbose=False, emit=events.append
                )
                self.assertIn("cache hit and verified", events[-1])
                self.assertEqual(dl.call_count, 1)
                self.assertEqual((imgs1, vid1), (imgs2, vid2))
                # Corrupted video triggers a fresh UUIDv4 download
                with files.path(vid1).open("wb") as stream:
                    stream.write(b"corrupted-bytes")
                imgs3, vid3 = bm._default_compatibility_inputs(
                    cache=True, cache_dir=cache_root, verbose=False
                )
                self.assertEqual(dl.call_count, 2)
                self.assertNotEqual(imgs3.parent, imgs1.parent)
                # cache=False with cache_dir raises ValueError
                with self.assertRaisesRegex(ValueError, "cache_dir"):
                    bm._default_compatibility_inputs(cache=False, cache_dir=cache_root)
                # custom source & video_source with cache_dir raises ValueError
                with self.assertRaisesRegex(ValueError, "cache_dir"):
                    bm._resolve_compatibility_inputs(
                        imgs1, vid1, cache=True, cache_dir=cache_root
                    )
                # cache=False (without cache_dir) forces another distinct UUIDv4 folder
                with patch.object(bm, "_COMPAT_DATA_CACHE", str(cache_root)):
                    imgs4, vid4 = bm._default_compatibility_inputs(
                        cache=False, verbose=False
                    )
                self.assertEqual(dl.call_count, 3)
                self.assertNotEqual(imgs4.parent, imgs3.parent)

    def test_benchmark_config_applies_session_defaults_and_allows_explicit_none(self):
        from klygo import models

        definition = self.model.metadata.to_dict()
        definition["class"] = "test.models.test_benchmark.BenchmarkDetector"
        try:
            models.benchmark.config.clear()
            models.benchmark.config.update(
                device="cpu",
                log_timezone=7,
                log_color=False,
                timeout=123,
            )
            with tempfile.TemporaryDirectory() as root:
                report = models.benchmark(
                    [definition],
                    source=self.images,
                    video_source=self.video,
                    modules=["loading"],
                    save=files.path(root) / "cfg_run",
                    verbose=False,
                )
                self.assertTrue(report["passed"], report)
                self.assertEqual(report["manifest"]["timeout"], 123)
                self.assertEqual(report["manifest"]["jobs"][0]["runtime"]["device"], "cpu")
                # Explicit device=None overrides benchmark.config["device"]
                report2 = models.benchmark(
                    [definition],
                    source=self.images,
                    video_source=self.video,
                    modules=["loading"],
                    device=None,
                    save=files.path(root) / "cfg_override",
                    verbose=False,
                )
                self.assertTrue(report2["passed"], report2)
                self.assertIsNone(report2["manifest"]["jobs"][0]["runtime"].get("device"))
                # Instance model.benchmark() inherits models.benchmark.config too
                models.benchmark.config.update(
                    preset="compatibility",
                    seed=77,
                    verbose=False,
                )
                report3 = self.model.benchmark(
                    source=self.images,
                    video_source=self.video,
                    modules=["loading"],
                    device=None,
                    save=files.path(root) / "cfg_instance",
                )
                self.assertTrue(report3["passed"], report3)
                self.assertEqual(report3["manifest"]["seed"], 77)
                # warmup() stays isolated from session benchmark.config
                self.model.warmup()
        finally:
            models.benchmark.config.clear()
