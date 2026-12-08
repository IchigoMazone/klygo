"""Directed and round-trip conversion contracts with native fixture encodings."""

from itertools import permutations
from tempfile import TemporaryDirectory
import unittest
from PIL import Image
from klygo import datasets, files
from klygo.datasets._conversion_records import read, payload


class TestMultiFormatConversion(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = files.path(self.tmp.name)
        self.source = self.root / "source"
        files.mkdir(self.source / "annotations")
        for index, split in enumerate(("train", "val", "test")):
            files.mkdir(self.source / "images" / split)
            Image.new("RGB", (40, 30), (index*30, 40, 50)).save(self.source / "images" / split / "same.png")
            doc = {"categories": [{"id": 2, "name": "cat"}, {"id": 9, "name": "dog"}, {"id": 14, "name": "unused"}],
                   "images": [{"id": index+1, "file_name": f"{split}/same.png", "width": 40, "height": 30}],
                   "annotations": [] if split == "test" else [{"id": index+1, "image_id": index+1, "category_id": 9,
                                                               "bbox": [2, 4, 12, 10], "iscrowd": 0}]}
            files.save(self.source / "annotations" / f"instances_{split}.json", doc, verbose=False)

    def tearDown(self):
        self.tmp.cleanup()

    def snapshot(self, root, format):
        names, samples = read(root, format)
        return names, {str(sample["id"]): sample for sample in samples}

    def test_twelve_directions_and_round_trips(self):
        roots = {"coco": self.source}
        for format in ("yolo", "voc", "tfrecord"):
            destination = self.root / format
            datasets.convert(self.source, destination, src_format="coco", dst_format=format, mode="preserve")
            roots[format] = destination
        expected_names, expected = self.snapshot(self.source, "coco")
        for source, target in permutations(roots, 2):
            with self.subTest(source=source, target=target):
                destination = self.root / f"{source}-{target}"
                datasets.convert(roots[source], destination, src_format=source, dst_format=target, mode="preserve", pixel_tolerance=1e-4)
                for root, format in ((destination, target),):
                    names, samples = self.snapshot(root, format)
                    self.assertEqual(names, expected_names)
                    self.assertEqual(set(samples), set(expected))
                    for identity, sample in samples.items():
                        original = expected[identity]
                        self.assertEqual(payload(sample), payload(original))
                        self.assertEqual(sample["split"], original["split"])
                        self.assertEqual(len(sample["objects"]), len(original["objects"]))
                        for obj, prior in zip(sample["objects"], original["objects"]):
                            self.assertEqual(obj["category_id"], prior["category_id"])
                            for a, b in zip(obj["box"], prior["box"]):
                                self.assertAlmostEqual(a, b, delta=1e-4)
                roundtrip = self.root / f"{source}-{target}-back"
                datasets.convert(destination, roundtrip, src_format=target, dst_format=source, mode="preserve", pixel_tolerance=1e-4)
                names, samples = self.snapshot(roundtrip, source)
                self.assertEqual(names, expected_names)
                self.assertEqual(set(samples), set(expected))
                for identity, sample in samples.items():
                    prior = expected[identity]
                    self.assertEqual(payload(sample), payload(prior))
                    self.assertEqual(sample["split"], prior["split"])
                    self.assertEqual(len(sample["objects"]), len(prior["objects"]))
                    for obj, original in zip(sample["objects"], prior["objects"], strict=True):
                        self.assertEqual(obj["category_id"], original["category_id"])
                        for actual, wanted in zip(obj["box"], original["box"], strict=True):
                            self.assertAlmostEqual(actual, wanted, delta=1e-4)

    def test_fractional_or_boolean_category_ids_are_rejected(self):
        path = self.source/"annotations"/"instances_train.json"
        original = files.load(path, verbose=False)
        for identity in (2.5, True, "2"):
            with self.subTest(identity=identity):
                original["categories"][0]["id"] = identity
                files.save(path, original, overwrite=True, verbose=False)
                with self.assertRaisesRegex(ValueError, "category IDs"):
                    datasets.convert(self.source, self.root/"invalid-ids", src_format="coco", dst_format="yolo", mode="preserve")
                self.assertFalse(files.exists(self.root/"invalid-ids"))

    def test_strict_rejects_information_and_precision_loss_atomically(self):
        path = self.source / "annotations" / "instances_train.json"
        doc = files.load(path, verbose=False)
        doc["annotations"][0]["iscrowd"] = 1
        files.save(path, doc, overwrite=True, verbose=False)
        destination = self.root / "rejected"
        with self.assertRaisesRegex(ValueError, "iscrowd"):
            datasets.convert(self.source, destination, src_format="coco", dst_format="yolo", mode="strict")
        self.assertFalse(files.exists(destination))
        doc["annotations"][0]["iscrowd"] = 0
        doc["annotations"][0]["bbox"][0] = 2.25
        files.save(path, doc, overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, "precision|pixel_tolerance"):
            datasets.convert(self.source, destination, src_format="coco", dst_format="voc", mode="strict")
        self.assertFalse(files.exists(destination))

    def test_native_yolo_can_be_loaded_without_sidecar(self):
        destination = self.root / "yolo"
        datasets.convert(self.source, destination, src_format="coco", dst_format="yolo", mode="strict")
        flat = self.root / "flat"
        datasets.unpartition(destination, flat, verbose=False)
        result = datasets.load(flat, format="yolo", verbose=False)
        self.assertEqual(len(result), 3)
        self.assertEqual(sum(len(frame) for frame in result), 2)

    def test_reference_coco_ingestion_and_extra_metadata_preservation(self):
        from pycocotools.coco import COCO
        path = self.source/"annotations"/"instances_train.json"
        doc = files.load(path,verbose=False)
        doc["info"] = {"description":"native fixture"}
        doc["categories"][0]["supercategory"] = "animal"
        files.save(path,doc,overwrite=True,verbose=False)
        middle = self.root/"middle"
        datasets.convert(self.source,middle,src_format="coco",dst_format="yolo",mode="preserve")
        back = self.root/"back"
        datasets.convert(middle,back,src_format="yolo",dst_format="coco",mode="preserve")
        restored = COCO(str(back/"annotations"/"instances_train.json"))
        self.assertEqual(len(restored.imgs),1)
        self.assertEqual(len(restored.anns),1)
        self.assertEqual(restored.dataset["info"],doc["info"])
        self.assertEqual(restored.dataset["categories"][0]["supercategory"],"animal")

    def test_missing_labels_bounds_and_path_traversal(self):
        path = self.source/"annotations"/"instances_train.json"
        doc = files.load(path,verbose=False)
        for invalid in ([float("nan"),0,10,10],[-1,0,10,10]):
            doc["annotations"][0]["bbox"] = invalid
            files.save(path,doc,overwrite=True,verbose=False)
            with self.assertRaises(ValueError):
                datasets.convert(self.source,self.root/"invalid",src_format="coco",dst_format="yolo",mode="strict")
        doc["images"][0]["file_name"] = "../escape.png"
        files.save(path,doc,overwrite=True,verbose=False)
        with self.assertRaisesRegex(ValueError,"escapes"):
            datasets.convert(self.source,self.root/"invalid",src_format="coco",dst_format="yolo",mode="strict")


if __name__ == "__main__":
    unittest.main()
