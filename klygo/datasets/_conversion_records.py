"""Validated detection records and native readers for explicit conversion modes."""

from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import io
import math
import re
import xml.etree.ElementTree as ET
from PIL import Image
from klygo import files
from ._structure import IMAGE_EXTENSIONS

FORMATS = {"yolo", "coco", "voc", "tfrecord"}
SIDECAR = "klygo-conversion.json"


def safe(root, relative):
    path = files.join(root, relative)
    if not files.is_within(path, root):
        raise ValueError(f"Dataset path escapes its root: {relative}")
    return path


def names_map(value):
    if isinstance(value, (str, bytes)) or value is None:
        raise ValueError("Class names must be a mapping or sequence")
    entries = value.items() if isinstance(value, dict) else enumerate(value)
    result = {}
    for key, name in entries:
        cid = int(key) if isinstance(key, str) and key.isdecimal() else key
        if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0 or cid in result:
            raise ValueError("Class IDs must be distinct non-negative integers")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Class names must be non-empty strings")
        result[cid] = name
    if not result or len(set(result.values())) != len(result):
        raise ValueError("Class names must be non-empty and unique")
    return result


def payload(sample):
    if "encoded" in sample:
        return sample["encoded"]
    with sample["path"].open("rb") as stream:
        return stream.read()


def validate(sample, names):
    data = payload(sample)
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        size = image.size
    if size != (sample["width"], sample["height"]):
        raise ValueError(f"Declared dimensions differ from encoded image: {sample['file']}")
    for obj in sample["objects"]:
        cid = obj["category_id"]
        if isinstance(cid, bool) or not isinstance(cid, int) or cid not in names:
            raise ValueError(f"Undeclared category: {obj['category_id']}")
        x1, y1, x2, y2 = obj["box"]
        if not all(math.isfinite(v) for v in obj["box"]) or not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
            raise ValueError(f"Invalid or out-of-bounds box: {sample['file']}")
    sample["sha256"] = hashlib.sha256(data).hexdigest()


def _sample(path, relative, split, width=None, height=None, identity=None, objects=None, metadata=None):
    if width is None or height is None:
        with Image.open(path) as image:
            width, height = image.size
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or value <= 0 for value in (width, height)):
        raise ValueError("Image dimensions must be finite positive integers")
    return {"path": path, "file": relative, "split": split, "width": int(width), "height": int(height),
            "id": identity if identity is not None else f"{split}/{relative}", "objects": objects or [], "metadata": metadata or {}}


def _yolo(root, classes, missing_labels):
    settings = files.load(root / "data.yaml", verbose=False) if files.is_file(root / "data.yaml") else {}
    names = names_map(classes if classes is not None else settings.get("names", {}))
    splits = []
    for split in ("train", "val", "test"):
        entry = settings.get(split)
        if entry:
            entries = entry if isinstance(entry, list) else [entry]
            for item in entries:
                path = safe(root, item)
                if not files.is_dir(path):
                    raise ValueError("YOLO split entries must be contained image directories")
                splits.append((split, path))
        elif files.is_dir(root / "images" / split):
            splits.append((split, root / "images" / split))
    if not splits:
        splits = [("unpartitioned", root / "images")]

    def samples():
        seen_labels = set()
        for split, image_root in splits:
            for path in sorted(files.find(image_root, "*", recursive=True)):
                if files.extension(path).lower() not in IMAGE_EXTENSIONS:
                    continue
                if not files.is_within(path, root):
                    raise ValueError("Image symlink escapes dataset root")
                local = files.relative(path, image_root)
                image_parts = files.relative(image_root, root).parts
                if image_parts and image_parts[0] == "images":
                    relative = files.relative(path, root / "images")
                    label = root / "labels" / files.with_extension(relative, ".txt")
                else:
                    relative = files.path(split) / local
                    label = image_root.parent / "labels" / files.with_extension(local, ".txt")
                if label in seen_labels or not files.is_within(label, root):
                    raise ValueError("YOLO label paths collide or escape the dataset root")
                seen_labels.add(label)
                record = _sample(path, str(relative).replace("\\", "/"), split)
                if not files.is_file(label) and missing_labels == "error":
                    raise FileNotFoundError(f"Missing label file: {label}")
                for line in files.load(label, as_lines=True, verbose=False) if files.is_file(label) else []:
                    if not line.strip():
                        continue
                    values = line.split()
                    if len(values) != 5 or not re.fullmatch(r"[0-9]+", values[0]):
                        raise ValueError(f"Malformed YOLO row in {label}")
                    cid = int(values[0])
                    cx, cy, w, h = map(float, values[1:])
                    width, height = record["width"], record["height"]
                    record["objects"].append({"category_id": cid, "box": [(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height], "metadata": {}})
                record["metadata"]["label_missing"] = not files.is_file(label)
                yield record
    return names, samples()


def _coco(root, annotations, images, classes):
    if annotations is not None:
        paths = [files.path(annotations)]
    else:
        paths = sorted(files.find(root / "annotations", "instances_*.json")) if files.is_dir(root / "annotations") else []
        if not paths:
            candidates = files.find(root, "*.json", recursive=True)
            candidates = [path for path in candidates if path.name != SIDECAR]
            if len(candidates) != 1:
                raise ValueError("COCO annotations are ambiguous; specify annotations= explicitly")
            paths = candidates
    documents = [(path, files.load(path, verbose=False)) for path in paths]
    from collections import Counter
    image_id_counts = Counter(image["id"] for _, doc in documents for image in doc["images"])
    categories = {}
    for _, doc in documents:
        local = {}
        for cat in doc["categories"]:
            cid = cat["id"]
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
                raise ValueError("COCO category IDs must be non-negative integers")
            if cid in local or (cid in categories and categories[cid] != cat["name"]):
                raise ValueError("Duplicate or conflicting COCO category IDs")
            local[cid] = cat["name"]
        categories.update(local)
    names = names_map(categories)
    if classes is not None and names_map(classes) != names:
        raise ValueError("Explicit classes must match the native category IDs and names")

    def samples():
        for path, doc in documents:
            split = path.stem.removeprefix("instances_") if path.stem.startswith("instances_") else "unpartitioned"
            if split not in {"train", "val", "test", "unpartitioned"}:
                split = {"train2017": "train", "val2017": "val"}.get(split, split)
            grouped, ids, annotation_ids = defaultdict(list), set(), set()
            for image in doc["images"]:
                if image["id"] in ids:
                    raise ValueError("Duplicate COCO image IDs")
                ids.add(image["id"])
            for ann in doc.get("annotations", []):
                if ann["id"] in annotation_ids or ann["image_id"] not in ids:
                    raise ValueError("Duplicate annotation ID or unknown COCO image ID")
                annotation_ids.add(ann["id"])
                x, y, w, h = map(float, ann["bbox"])
                grouped[ann["image_id"]].append({"category_id": ann["category_id"], "box": [x, y, x+w, y+h], "metadata": ann})
            for image_index, image in enumerate(doc["images"]):
                relative = image["file_name"]
                bases = [files.path(images)] if images is not None else [root, root / "images" / split, root / "images", root / split, root / f"{split}2017"]
                candidates = [safe(base, relative) for base in bases]
                location = next((candidate for candidate in candidates if files.is_file(candidate)), None)
                if location is None:
                    raise FileNotFoundError(f"COCO image not found: {relative}")
                metadata = dict(image)
                if image_index == 0:
                    metadata["_coco_document"] = {key: value for key, value in doc.items() if key not in {"images", "annotations"}}
                identity = f"{split}:{image['id']}" if image_id_counts[image["id"]] > 1 else image["id"]
                yield _sample(location, relative, split, image.get("width"), image.get("height"), identity, grouped[image["id"]], metadata)
    return names, samples()


def _voc(root, annotations, images, classes, one_based, missing_labels):
    annotation_root = files.path(annotations) if annotations is not None else root / "Annotations"
    image_root = files.path(images) if images is not None else root / "JPEGImages"
    xml_paths = sorted(files.find(annotation_root, "*.xml", recursive=True))
    labels = sorted({obj.findtext("name") for path in xml_paths for obj in ET.parse(path).getroot().findall("object")})
    names = names_map(classes if classes is not None else labels)
    lookup = {name: cid for cid, name in names.items()}
    memberships = {}
    for split in ("train", "val", "test"):
        path = root / "ImageSets" / "Main" / f"{split}.txt"
        if files.is_file(path):
            for stem in files.load(path, as_lines=True, verbose=False):
                if stem in memberships:
                    raise ValueError(f"Cross-split image overlap: {stem}")
                memberships[stem] = split

    def samples():
        seen = set()
        for image in sorted(files.find(image_root, "*", recursive=True)):
            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            relative = files.relative(image, image_root)
            stem = str(files.with_extension(relative, "")).replace("\\", "/")
            if stem in seen:
                raise ValueError("VOC image stems collide")
            seen.add(stem)
            path = annotation_root / files.with_extension(relative, ".xml")
            sample = _sample(image, str(relative), memberships.get(stem, "unpartitioned"))
            if not files.is_file(path):
                if missing_labels == "error":
                    raise FileNotFoundError(f"Missing VOC XML: {path}")
                sample["metadata"]["label_missing"] = True
                yield sample
                continue
            if not files.is_within(path, annotation_root):
                raise ValueError("VOC annotation symlink escapes its root")
            xml = ET.parse(path).getroot()
            sample["metadata"]["voc_xml"] = ET.tostring(xml, encoding="unicode")
            width, height = xml.findtext("size/width"), xml.findtext("size/height")
            if width and height and (int(width), int(height)) != (sample["width"], sample["height"]):
                raise ValueError("VOC XML dimensions differ from encoded image")
            for obj in xml.findall("object"):
                name = obj.findtext("name")
                if name not in lookup:
                    raise ValueError(f"Undeclared VOC class: {name}")
                box = [float(obj.findtext(f"bndbox/{field}")) for field in ("xmin", "ymin", "xmax", "ymax")]
                if one_based:
                    box[0] -= 1
                    box[1] -= 1
                sample["objects"].append({"category_id": lookup[name], "box": box,
                    "metadata": {**{field: int(obj.findtext(field, "0")) for field in ("difficult", "truncated")},
                                 "voc_object_xml": ET.tostring(obj, encoding="unicode")}})
            yield sample
        if set(memberships) - seen:
            raise ValueError("VOC split references missing images")
    return names, samples()


def _tfrecord(root, classes):
    import tensorflow as tf
    paths = sorted(set(files.find(root, "*.tfrecord*", recursive=True) + files.find(root, "*.record*", recursive=True)))
    if not paths:
        raise FileNotFoundError("No TFRecord files found")
    label_map = root / "label_map.pbtxt"
    labels = {}
    if files.is_file(label_map):
        with label_map.open("r", encoding="utf-8") as stream:
            for block in re.findall(r"item\s*\{([^}]+)\}", stream.read()):
                identity = re.search(r"\bid\s*:\s*(-?\d+)", block)
                label = re.search(r'''\bname\s*:\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')''', block)
                if identity is None or label is None:
                    raise ValueError("TFRecord label map items require an ID and name")
                cid = int(identity.group(1))
                if cid < 1 or cid in labels:
                    raise ValueError("TFRecord label map IDs must be distinct positive integers")
                labels[cid] = ast.literal_eval(label.group(1))
    names = names_map(classes if classes is not None else labels)

    def samples():
        for path in paths:
            split = path.name.split('.')[0]
            if split not in {"train", "val", "test", "unpartitioned"}:
                raise ValueError("TFRecord shard names must begin with the split name")
            dataset = tf.data.TFRecordDataset(str(path), num_parallel_reads=1)
            options = tf.data.Options()
            options.threading.private_threadpool_size = 1
            for serialized in dataset.with_options(options):
                example = tf.train.Example.FromString(bytes(serialized.numpy()))
                features = example.features.feature
                def value(key, kind):
                    return list(getattr(features[key], kind).value)
                encoded = value("image/encoded", "bytes_list")[0]
                width = value("image/width", "int64_list")[0]
                height = value("image/height", "int64_list")[0]
                filename = value("image/filename", "bytes_list")[0].decode("utf-8")
                source = value("image/source_id", "bytes_list")
                sample = {"encoded": encoded, "file": filename, "split": split, "width": width, "height": height,
                          "id": source[0].decode("utf-8") if source else filename, "objects": [], "metadata": {}}
                coords = [value(f"image/object/bbox/{key}", "float_list") for key in ("xmin", "ymin", "xmax", "ymax")]
                cids = value("image/object/class/label", "int64_list")
                text = value("image/object/class/text", "bytes_list")
                if any(len(column) != len(cids) for column in coords) or (text and len(text) != len(cids)):
                    raise ValueError("TFRecord box/class arrays have different lengths")
                for index, cid in enumerate(cids):
                    if cid < 1 or cid not in names or (text and text[index].decode("utf-8") != names[cid]):
                        raise ValueError("TFRecord class labels/text disagree with label map")
                    sample["objects"].append({"category_id": cid, "box": [coords[j][index] * (width if j % 2 == 0 else height) for j in range(4)], "metadata": {}})
                from google.protobuf.json_format import MessageToDict
                sample["metadata"]["tf_features"] = MessageToDict(example)
                yield sample
    return names, samples()


def read(root, format, *, classes=None, annotations=None, images=None, voc_1_based=False, missing_labels="error"):
    sidecar_path = root / SIDECAR
    sidecar = files.load(sidecar_path, verbose=False) if files.is_file(sidecar_path) else None
    if sidecar and sidecar.get("version") != 1:
        raise ValueError("Unsupported conversion sidecar version")
    native_classes = classes
    if sidecar and format == "voc" and classes is None:
        native_classes = {int(key): value for key, value in sidecar["native_names"].items()}
    if format == "yolo":
        names, samples = _yolo(root, native_classes, missing_labels)
    elif format == "coco":
        names, samples = _coco(root, annotations, images, native_classes)
    elif format == "voc":
        names, samples = _voc(root, annotations, images, native_classes, voc_1_based, missing_labels)
    else:
        names, samples = _tfrecord(root, native_classes)
    if sidecar is None:
        return names, samples
    source_names = {int(key): value for key, value in sidecar["names"].items()}
    native_names = {int(key): value for key, value in sidecar["native_names"].items()}
    if names != native_names:
        raise ValueError("Native vocabulary differs from conversion sidecar")
    mapping = {int(key): int(value) for key, value in sidecar["category_map"].items()}
    entries = {entry["output_file"]: entry for entry in sidecar["samples"]}

    def restored():
        for sample in samples:
            key = str(sample["file"]).replace("\\", "/")
            # Writers store a unique basename; split layout may add a directory.
            matches = [entry for file, entry in entries.items() if file == key or file.endswith('/'+key)]
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous sidecar sample")
            entry = matches[0]
            if hashlib.sha256(payload(sample)).hexdigest() != entry["sha256"]:
                raise ValueError("Encoded image does not match conversion sidecar")
            if len(sample["objects"]) != len(entry["objects"]):
                raise ValueError("Native annotation count differs from conversion sidecar")
            for obj, saved in zip(sample["objects"], entry["objects"]):
                obj["category_id"] = mapping[obj["category_id"]]
                if obj["category_id"] != saved["category_id"]:
                    raise ValueError("Native labels differ from conversion sidecar")
                obj["metadata"] = saved["metadata"]
            sample.update(id=entry["id"], metadata=entry["metadata"])
            yield sample
    return source_names, restored()
