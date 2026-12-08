"""Native detection writers with explicit precision and information-loss policy."""

from __future__ import annotations

from collections import defaultdict
import json
import math
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from klygo import files
from ._conversion_records import SIDECAR, payload, validate


def _information_loss(sample, target):
    losses = []
    metadata = sample["metadata"]
    if target != "coco":
        document = metadata.get("_coco_document", {})
        if set(document) - {"categories"}:
            losses.append("COCO document metadata")
        if any(set(cat) - {"id", "name"} for cat in document.get("categories", [])):
            losses.append("COCO category metadata")
        if set(metadata) - {"id", "file_name", "width", "height", "_coco_document", "tf_features", "voc_xml", "label_missing"}:
            losses.append("image metadata")
    if target != "tfrecord" and "tf_features" in metadata:
        standard = {"image/encoded", "image/filename", "image/source_id", "image/format", "image/width", "image/height", "image/object/class/label", "image/object/class/text", "image/object/bbox/xmin", "image/object/bbox/ymin", "image/object/bbox/xmax", "image/object/bbox/ymax"}
        if set(metadata["tf_features"].get("features", {}).get("feature", {})) - standard:
            losses.append("extra TFRecord features")
    if target != "voc" and metadata.get("voc_xml"):
        xml = ET.fromstring(metadata["voc_xml"])
        if any(child.tag not in {"filename", "size", "object"} for child in xml):
            losses.append("VOC document metadata")
    for obj in sample["objects"]:
        meta = obj["metadata"]
        if target != "voc" and meta.get("voc_object_xml"):
            xml = ET.fromstring(meta["voc_object_xml"])
            if any(child.tag not in {"name", "bndbox", "difficult", "truncated"} for child in xml):
                losses.append("VOC object metadata")
        if target != "coco":
            if meta.get("iscrowd"):
                losses.append("iscrowd")
            if meta.get("segmentation"):
                losses.append("segmentation")
            unknown = set(meta) - {"id", "image_id", "bbox", "area", "category_id", "iscrowd", "segmentation", "difficult", "truncated", "voc_object_xml"}
            losses.extend(sorted(unknown))
        if target != "voc":
            losses.extend(key for key in ("difficult", "truncated") if meta.get(key))
    return sorted(set(losses))


def _tf_example(sample, data, filename, ids, names, tolerance, mode, audit):
    import tensorflow as tf
    features = {}
    if sample["metadata"].get("tf_features"):
        from google.protobuf.json_format import ParseDict
        features.update(ParseDict(sample["metadata"]["tf_features"], tf.train.Example()).features.feature)
    def feature(key, values, kind):
        features[key] = tf.train.Feature(**{kind: getattr(tf.train, {"bytes_list": "BytesList", "int64_list": "Int64List", "float_list": "FloatList"}[kind])(value=values)})
    feature("image/encoded", [data], "bytes_list")
    feature("image/filename", [filename.encode()], "bytes_list")
    feature("image/source_id", [str(sample["id"]).encode()], "bytes_list")
    feature("image/format", [files.extension(filename).lstrip('.').encode()], "bytes_list")
    feature("image/width", [sample["width"]], "int64_list")
    feature("image/height", [sample["height"]], "int64_list")
    for j, key in enumerate(("xmin", "ymin", "xmax", "ymax")):
        scale = sample["width"] if j % 2 == 0 else sample["height"]
        values = [obj["box"][j] / scale for obj in sample["objects"]]
        if any(abs(float(np.float32(value))*scale - value*scale) > tolerance for value in values):
            if mode != "lossy":
                raise ValueError("TFRecord float32 coordinate error exceeds pixel_tolerance")
            audit.append({"image": filename, "loss": "float32 precision"})
        feature(f"image/object/bbox/{key}", values, "float_list")
    feature("image/object/class/label", [ids[obj["category_id"]] for obj in sample["objects"]], "int64_list")
    feature("image/object/class/text", [names[obj["category_id"]].encode() for obj in sample["objects"]], "bytes_list")
    return tf.train.Example(features=tf.train.Features(feature=features)).SerializeToString()


def write(samples, names, root, format, *, mode, voc_1_based, pixel_tolerance, image_ids):
    source_ids = sorted(names)
    start = 1 if format in {"coco", "tfrecord"} else 0
    ids = {cid: index + start for index, cid in enumerate(source_ids)}
    native_names = {ids[cid]: names[cid] for cid in source_ids}
    manifest = {"version": 1, "source_format": None, "format": format, "names": names,
                "native_names": native_names, "category_map": {ids[cid]: cid for cid in source_ids},
                "samples": [], "audit": [], "pixel_tolerance": pixel_tolerance}
    coco, splits, writers = {}, defaultdict(list), {}
    paths, digests, selected = set(), {}, {str(value) for value in image_ids} if image_ids is not None else None
    annotation_id = 0
    try:
        for index, sample in enumerate(samples):
            if selected is not None and str(sample["id"]) not in selected and sample["file"] not in selected and files.stem(sample["file"]) not in selected:
                continue
            validate(sample, names)
            split = sample["split"]
            if split not in {"train", "val", "test", "unpartitioned"}:
                raise ValueError(f"Unrecognized split {split!r}; provide train, val, test or unpartitioned")
            identity = (split, sample["file"].casefold())
            if identity in paths:
                raise ValueError("Duplicate source sample path")
            paths.add(identity)
            digest = sample["sha256"]
            if digest in digests and digests[digest] != split:
                raise ValueError("Identical image bytes occur in different splits")
            digests[digest] = split
            losses = _information_loss(sample, format)
            if losses:
                if mode == "strict":
                    raise ValueError(f"Target {format} cannot represent: {losses}")
                manifest["audit"].append({"image": sample["file"], "loss": losses})
            filename = f"{index:08d}_{files.name(sample['file'])}"
            stem = files.stem(filename)
            data = payload(sample)
            output_file = f"{split}/{filename}" if format in {"yolo", "coco"} else filename
            if format != "tfrecord":
                image_dir = root / ("JPEGImages" if format == "voc" else "images")
                destination = image_dir / output_file
                files.mkdir(destination.parent)
                with destination.open("wb") as stream:
                    stream.write(data)
            if format == "yolo":
                label = root / "labels" / split / f"{stem}.txt"
                files.mkdir(label.parent)
                lines = []
                for obj in sample["objects"]:
                    x1, y1, x2, y2 = obj["box"]
                    coords = [(x1+x2)/2/sample["width"], (y1+y2)/2/sample["height"], (x2-x1)/sample["width"], (y2-y1)/sample["height"]]
                    lines.append(f"{ids[obj['category_id']]} " + " ".join(format_number(value) for value in coords))
                files.save(label, "\n".join(lines), overwrite=True, verbose=False)
            elif format == "coco":
                doc = coco.setdefault(split, {"images": [], "annotations": [], "categories": [{"id": cid, "name": name} for cid, name in native_names.items()]})
                source_doc = sample["metadata"].get("_coco_document", {})
                doc.update({key: value for key, value in source_doc.items() if key != "categories"})
                category_meta = {cat["name"]: cat for cat in source_doc.get("categories", [])}
                if category_meta:
                    doc["categories"] = [{**category_meta.get(name, {}), "id": cid, "name": name} for cid,name in native_names.items()]
                image_id = index + 1
                image = {key: value for key,value in sample["metadata"].items() if key not in {"_coco_document", "tf_features", "voc_xml", "label_missing"}}
                image.update(id=image_id, file_name=output_file, width=sample["width"], height=sample["height"])
                doc["images"].append(image)
                for obj in sample["objects"]:
                    annotation_id += 1
                    x1, y1, x2, y2 = obj["box"]
                    ann = {key: value for key,value in obj["metadata"].items() if key != "voc_object_xml"}
                    ann.update(id=annotation_id, image_id=image_id, category_id=ids[obj["category_id"]], bbox=[x1,y1,x2-x1,y2-y1], area=ann.get("area", (x2-x1)*(y2-y1)), iscrowd=int(ann.get("iscrowd", 0)))
                    doc["annotations"].append(ann)
            elif format == "voc":
                xml = ET.fromstring(sample["metadata"]["voc_xml"]) if sample["metadata"].get("voc_xml") else ET.Element("annotation")
                for child in list(xml):
                    if child.tag in {"filename", "size", "object"}:
                        xml.remove(child)
                ET.SubElement(xml, "filename").text = filename
                size = ET.SubElement(xml, "size")
                for key, value in (("width", sample["width"]), ("height", sample["height"]), ("depth", 3)):
                    ET.SubElement(size, key).text = str(value)
                for obj in sample["objects"]:
                    element = ET.fromstring(obj["metadata"]["voc_object_xml"]) if obj["metadata"].get("voc_object_xml") else ET.Element("object")
                    for child in list(element):
                        if child.tag in {"name", "bndbox", "difficult", "truncated"}:
                            element.remove(child)
                    xml.append(element)
                    ET.SubElement(element, "name").text = names[obj["category_id"]]
                    for key in ("difficult", "truncated"):
                        ET.SubElement(element, key).text = str(obj["metadata"].get(key, 0))
                    box = list(obj["box"])
                    if voc_1_based:
                        box[0] += 1
                        box[1] += 1
                    rounded = [round(value) for value in box]
                    if any(abs(value - integer) > pixel_tolerance for value, integer in zip(box, rounded)):
                        if mode != "lossy":
                            raise ValueError("VOC integer coordinate error exceeds pixel_tolerance")
                        manifest["audit"].append({"image": filename, "loss": "VOC integer precision"})
                    if rounded[2] <= rounded[0] - int(voc_1_based) or rounded[3] <= rounded[1] - int(voc_1_based):
                        raise ValueError("VOC rounding collapses bounding box")
                    bnd = ET.SubElement(element, "bndbox")
                    for key, value in zip(("xmin", "ymin", "xmax", "ymax"), rounded):
                        ET.SubElement(bnd, key).text = str(value)
                xml_path = root / "Annotations" / f"{stem}.xml"
                files.mkdir(xml_path.parent)
                ET.ElementTree(xml).write(xml_path, encoding="utf-8", xml_declaration=True)
            else:
                if split not in writers:
                    import tensorflow as tf
                    writers[split] = tf.io.TFRecordWriter(str(root / f"{split}.tfrecord"))
                writers[split].write(_tf_example(sample, data, filename, ids, names, pixel_tolerance, mode, manifest["audit"]))
            splits[split].append(stem)
            saved = {key: value for key, value in sample.items() if key not in {"path", "encoded"}}
            saved["output_file"] = output_file
            manifest["samples"].append(saved)
    finally:
        for writer in writers.values():
            writer.close()
    if not manifest["samples"]:
        raise ValueError("No dataset samples were selected")
    if format == "coco":
        files.mkdir(root / "annotations")
        for split, doc in coco.items():
            files.save(root / "annotations" / f"instances_{split}.json", doc, overwrite=True, verbose=False)
    elif format == "yolo":
        settings = {"path": ".", "names": native_names, "nc": len(native_names)}
        settings.update({split: f"images/{split}" for split in splits})
        files.save(root / "data.yaml", settings, overwrite=True, verbose=False)
    elif format == "voc":
        for split, stems in splits.items():
            path = root / "ImageSets" / "Main" / f"{split}.txt"
            files.mkdir(path.parent)
            files.save(path, "\n".join(stems), overwrite=True, verbose=False)
    else:
        label_map = "\n".join(f"item {{\n  id: {cid}\n  name: {json.dumps(name, ensure_ascii=False)}\n}}" for cid,name in native_names.items())
        with (root / "label_map.pbtxt").open("w", encoding="utf-8") as stream:
            stream.write(label_map)
    if mode == "lossy" and manifest["audit"]:
        warnings.warn(f"Conversion recorded {len(manifest['audit'])} information/precision losses", UserWarning, stacklevel=3)
    files.save(root / SIDECAR, manifest, overwrite=True, verbose=False)


def format_number(value):
    return format(value, ".17g")
