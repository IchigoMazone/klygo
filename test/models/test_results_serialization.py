"""Tests for bidirectional Detection Results serialization (Box, Detection, Detections)."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from klygo.models.detection.results import Box, Detection, DetectionGroup, Detections


class TestResultsSerialization(unittest.TestCase):
    def _sample_detections(self, image_path: Path | None = None) -> Detections:
        b1 = Box([10, 20, 50, 80], label="person", score=0.92, class_id=0, uid=101, track_id=7, metadata={"occluded": False})
        b2 = Box([100, 40, 180, 120], label="car", score=0.81, class_id=2, uid=102, track_id="t2", metadata={"lane": 1})
        d1 = Detection(
            [b1, b2],
            source_id="cam0",
            frame_index=0,
            source_path=str(image_path) if image_path is not None else None,
            image_size=(640, 480),
            metadata={"fps": 30},
            names={0: "person", 2: "car"},
        )
        d2 = Detection(
            [],
            source_id="cam0",
            frame_index=1,
            image_size=(640, 480),
            metadata={"empty": True},
            names={0: "person", 2: "car"},
        )
        return Detections([d1, d2], metadata={"model": "yolov8n"}, names={0: "person", 2: "car"})

    def test_box_detection_detections_roundtrip_and_metadata(self):
        original = self._sample_detections()

        # Box round-trip
        box = original[0][0]
        restored_box = Box.from_dict(box.to_dict())
        self.assertEqual(restored_box.to_dict(), box.to_dict())
        self.assertEqual(restored_box.uid, 101)
        self.assertEqual(restored_box.track_id, 7)

        # Detection round-trip
        frame = original[0]
        restored_frame = Detection.from_dict(frame.to_dict())
        self.assertEqual(restored_frame.to_dict(), frame.to_dict())
        self.assertEqual(restored_frame.identity, ("cam0", 0))
        self.assertEqual(restored_frame.names, {0: "person", 2: "car"})

        # Detections round-trip
        restored = Detections.from_dict(original.to_dict())
        self.assertEqual(restored.to_dict(), original.to_dict())
        self.assertEqual(restored.names, {0: "person", 2: "car"})
        self.assertEqual(restored.metadata, {"model": "yolov8n"})
        self.assertEqual([f.identity for f in restored], [("cam0", 0), ("cam0", 1)])

    def test_json_export_load_empty_and_lazy_source_restoration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            img_path = root / "frame0.png"
            Image.new("RGB", (640, 480), "white").save(img_path)

            original = self._sample_detections(image_path=img_path)
            json_path = root / "results.json"
            original.export(str(json_path), format="json", overwrite=True)

            loaded = Detections.load(json_path)
            self.assertEqual(loaded.to_dict(), original.to_dict())
            # Accessible image restores lazy source without eager pixel decode
            self.assertIsNotNone(loaded[0]._source)
            self.assertEqual(loaded[0].image_size, (640, 480))
            self.assertEqual(loaded.names, {0: "person", 2: "car"})

            # Missing source image still loads annotations cleanly
            img_path.unlink()
            loaded_missing = Detections.load(json_path)
            self.assertIsNone(loaded_missing[0]._source)
            self.assertEqual(loaded_missing.to_dict(), original.to_dict())

            # Empty Detections export -> load
            empty = Detections([], metadata={"run": "empty"})
            empty_json = root / "empty.json"
            empty.export(str(empty_json), format="json", overwrite=True)
            loaded_empty = Detections.load(empty_json)
            self.assertEqual(len(loaded_empty), 0)
            self.assertEqual(loaded_empty.to_dict(), empty.to_dict())

    def test_invalid_serialized_data_raises_cleanly(self):
        with self.assertRaises(TypeError):
            Box.from_dict("not a dict")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Box.from_dict({"label": "car"})
        with self.assertRaises(ValueError):
            Detection.from_dict({"boxes": []})
        with self.assertRaises(TypeError):
            Detection.from_dict({"image_size": (10, 10), "boxes": "bad"})
        with self.assertRaises(ValueError):
            Detections.from_dict({})
        with self.assertRaises(TypeError):
            Detections.from_dict({"frames": "bad"})

    def test_detection_group_and_cross_process_export_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out_a = root / "a.json"
            out_b = root / "b.json"

            worker_code = (
                "from klygo.models.detection.results import Box, Detection, Detections; "
                "d = Detection([Box([1, 2, 30, 40], label='person', score=0.9, class_id=0)], "
                "source_id='s0', frame_index=0, image_size=(100, 100), names={0: 'person'}); "
                f"Detections([d]).export({str(out_a)!r}, format='json', overwrite=True)"
            )
            proc = subprocess.run([sys.executable, "-c", worker_code], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            det_b = Detections([
                Detection(
                    [Box([5, 6, 40, 50], label="car", score=0.8, class_id=1)],
                    source_id="s0",
                    frame_index=0,
                    image_size=(100, 100),
                    names={1: "car"},
                )
            ])
            det_b.export(str(out_b), format="json", overwrite=True)

            loaded_a = Detections.load(out_a)
            loaded_b = Detections.load(out_b)
            group = DetectionGroup(loaded_a, loaded_b)
            group.keep(["person", "car"])
            group.compact()
            group.pack()
            self.assertEqual(len(group), 2)

    def test_total_frames_preservation_filtering_and_validation(self):
        original = self._sample_detections()
        self.assertEqual(original.total_frames, 2)
        self.assertEqual(original.count, 2)

        # Filter down to 1 frame -> total_frames stays 2, count becomes 1
        filtered = original.copy()
        filtered.where(lambda frame: frame.frame_index == 0)
        self.assertEqual(filtered.count, 1)
        self.assertEqual(filtered.total_frames, 2)

        restored = Detections.from_dict(filtered.to_dict())
        self.assertEqual(restored.count, 1)
        self.assertEqual(restored.total_frames, 2)
        self.assertEqual(restored.to_dict(), filtered.to_dict())

        # Empty filtered collection preserves initial total_frames
        empty_filtered = original.copy()
        empty_filtered.where(lambda _frame: False)
        self.assertEqual(empty_filtered.count, 0)
        self.assertEqual(empty_filtered.total_frames, 2)
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "filtered_empty.json"
            empty_filtered.export(str(p), format="json", overwrite=True)
            loaded = Detections.load(p)
            self.assertEqual(loaded.count, 0)
            self.assertEqual(loaded.total_frames, 2)
            self.assertEqual(loaded.to_dict(), empty_filtered.to_dict())

        # Legacy dict without total_frames uses constructor default (len(frames))
        legacy_payload = filtered.to_dict()
        legacy_payload.pop("total_frames")
        legacy_restored = Detections.from_dict(legacy_payload)
        self.assertEqual(legacy_restored.total_frames, 1)

        # Unknown count (None)
        none_payload = filtered.to_dict()
        none_payload["total_frames"] = None
        none_restored = Detections.from_dict(none_payload)
        self.assertIsNone(none_restored.total_frames)

        # Invalid total_frames rejected
        for bad in (-1, True, False, "2", 1.5):
            bad_payload = filtered.to_dict()
            bad_payload["total_frames"] = bad
            exc_type = ValueError if isinstance(bad, int) and not isinstance(bad, bool) else TypeError
            with self.assertRaises(exc_type):
                Detections.from_dict(bad_payload)


if __name__ == "__main__":
    unittest.main()
