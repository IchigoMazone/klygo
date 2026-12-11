"""Run both benchmark APIs offline with a deterministic detector."""

import sys

sys.path.pop(0)

import tempfile
from klygo import environments, files, models
from klygo.models.detection import results as outputs


class DemoDetector(models.Detector):
    """Exercise benchmark contracts without downloading a checkpoint."""

    def __init__(self, name="demo"):
        super().__init__(
            metadata={
                "model_id": name,
                "flags": {"model": False, "post": True},
                "priority": {"post": ["threshold"]},
                "model": {},
                "post": {"threshold": 0.25},
            },
            backend="Custom",
        )

    def forward(self, images, prompt=None, native=False, **kwargs):
        records = [
            {"boxes": [], "scores": [], "labels": [], "class_ids": []} for _ in images
        ]
        return records if native else outputs.build_detections(images, records)


def main(
    source="artifacts/benchmark_inputs/images_16",
    video_source="artifacts/benchmark_inputs/video_32f.mp4",
    run_registered=False,
):
    if run_registered:
        if not environments.exists("torch"):
            raise RuntimeError("Prepare the registered 'torch' environment before running this example.")
        report = models.benchmark(
            ["torch/tiny-yolov2-voc"],
            source=source,
            video_source=video_source,
            modules=["loading"],
            load_options={"torch/tiny-yolov2-voc": {"model_image_size": 32}},
            device="cpu",
            save="artifacts/benchmarks/external-example",
        )
        print("Target environments:", list(report["manifest"].get("target_environments", {})))
        print("Outcomes:", report["counts"])
        return
    # Optional real-backend level 2: installation and checkpoint download required.
    run_representative = False
    if run_representative:
        report = models.benchmark(
            ["ultralytics/yolov8n"],
            preset="representative",
            source=None,
            device=["cpu"],
            dtype=["float32"],
            device_map=[None],
            batch=[1, 4],
            workers=[0, 1],
            prefetch=[0, 1],
            stream=[False, True],
            seed=[42, 123],
            save="artifacts/benchmarks/representative-example",
            max_log_lines=30,
            log_interval=0.5,
        )
        print("Representative coverage:", report["coverage"])
    detector = DemoDetector()
    latency = detector.benchmark(iterations=2, warmup=0)
    print("Prepared-input images/second:", latency["fps"])
    if not files.exists(source) or not files.exists(video_source):
        print("Supply 16 real images and a real 32-frame video to run compatibility.")
        print("Usage: python examples/models/benchmark.py <images_16> <video_32f> [run_registered]")
        return
    with tempfile.TemporaryDirectory() as workspace:
        root = files.path(workspace)
        single = detector.benchmark(
            source=source,
            video_source=video_source,
            preset="compatibility",
            save=root / "single",
            save_outputs=False,  # Enable to retain annotated image/video results.
            verbose=True,
        )
        print("Single-model cases:", single["counts"])
        resumed = detector.benchmark(
            source=source,
            video_source=video_source,
            preset="compatibility",
            save=root / "single",
            resume=True,
            verbose=True,
        )
        print("Resumed cases:", resumed["counts"])

        # Enable after installing the real backends and checking available hardware.
        run_runtime_sweep = False
        if run_runtime_sweep:
            grid = models.benchmark(
                ["ultralytics/yolov8n", "huggingface/grounding-dino-tiny"],
                source=source,
                video_source=video_source,
                device=["cpu", "cuda:0"],
                dtype=["float32", "float16"],
                device_map=[None, "auto"],
                seed=[42, 123],
                max_log_lines=30,
                log_interval=0.5,
                save=root / "runtime-grid",
            )
            for case in grid["cases"]:
                print(case["model_id"], case["runtime"], case["status"])
            loaded = models.load("ultralytics/yolov8n", device="cpu", dtype="float32")
            instance_grid = loaded.benchmark(
                source=source,
                video_source=video_source,
                preset="compatibility",
                device=["cpu", "cuda:0"],
                dtype=["float32", "float16"],
                device_map=[None],
                save=root / "instance-grid",
            )
            print("Instance runtime outcomes:", instance_grid["counts"])


if __name__ == "__main__":
    main(*sys.argv[1:])
