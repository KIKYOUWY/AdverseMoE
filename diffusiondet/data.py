import json
import math
from pathlib import Path

import torch
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets.coco import load_coco_json


def read_degradation_label(filename):
    filename = Path(filename)
    label = json.loads(filename.read_text(encoding="utf-8-sig"))
    if not isinstance(label, dict):
        raise ValueError(f"Expected a JSON probability dictionary: {filename}")
    try:
        probabilities = [float(label[key]) for key in ("foggy", "dusty", "lowlight", "clear")]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid degradation fields in {filename}: {error}") from error
    if any(not math.isfinite(value) or value < 0 for value in probabilities) or abs(sum(probabilities)-1.0)>1e-4:
        raise ValueError(f"Expected finite nonnegative probabilities summing to 1: {filename}")
    return probabilities


def attach_degradation_label(record, directory):
    stem = Path(record["file_name"]).stem
    candidates = [Path(directory)/(stem+suffix) for suffix in (".txt", ".json")]
    files = [filename for filename in candidates if filename.is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one degradation label for {stem} in {directory}; found {files}")
    probabilities = read_degradation_label(files[0])
    if "degradation_probs" in record and not torch.allclose(torch.as_tensor(record["degradation_probs"]).float(), torch.tensor(probabilities), atol=1e-4):
        raise ValueError(f"Conflicting sidecar and per-image degradation labels: {files[0]}")
    record["degradation_probs"] = probabilities
    return record


def _lookup(mapping, record):
    filename = Path(record["file_name"]).name

    keys = [record.get("text_key"), str(record["image_id"]), filename,
            Path(filename).stem, Path(filename).stem + ".txt"]
    for key in keys:
        if key is not None and key in mapping:
            return mapping[key]
    return None


def register_manifest(filename):
    manifest = Path(filename).resolve()
    splits = json.loads(manifest.read_text(encoding="utf-8"))

    def resolve(path):
        path = Path(path)
        return str(path if path.is_absolute() else manifest.parent / path)

    for name, spec in splits.items():
        if name in DatasetCatalog.list():
            raise ValueError(f"Dataset already registered: {name}")
        ann, images = resolve(spec["annotations"]), resolve(spec["images"])

        def loader(name=name, spec=spec, ann=ann, images=images):
            records = load_coco_json(ann, images, name)
            if not spec.get("is_train", False):
                return records
            labels = json.loads(Path(resolve(spec["supervision"])).read_text(encoding="utf-8")) if spec.get("supervision") else {}
            cache = torch.load(resolve(spec["text_features"]), map_location="cpu", weights_only=True) if spec.get("text_features") else {}
            for record in records:
                label = _lookup(labels, record)
                if label is not None:
                    if not isinstance(label, dict):
                        raise ValueError("Each supervision record must be a dictionary.")

                    for key in ("degradation_probs", "degradation_label", "degradation_type", "pair_id", "text_key", "restoration_supervision"):
                        if key in label:
                            record[key] = label[key]
                if spec.get("degradation_type"):
                    record["degradation_type"] = spec["degradation_type"]
                if spec.get("degradation_labels"):
                    attach_degradation_label(record, resolve(spec["degradation_labels"]))
                if spec.get("restoration_supervision") is False:
                    record["restoration_supervision"] = False
                if label and label.get("clean_file_name"):
                    record["clean_file_name"] = resolve(label["clean_file_name"])
                elif spec.get("clean_images"):
                    clean_name = label.get("clean_filename", Path(record["file_name"]).name) if label else Path(record["file_name"]).name
                    record["clean_file_name"] = str(Path(resolve(spec["clean_images"])) / clean_name)
                if spec.get("text_features"):
                    feature = _lookup(cache, record)
                    if feature is None:
                        raise KeyError(f"Missing text feature: {name}/{record['image_id']}")
                    feature = torch.as_tensor(feature).float().reshape(-1)
                    if feature.shape != (512,) or not torch.isfinite(feature).all():
                        raise ValueError(f"Invalid semantic feature: {name}/{record['image_id']}")
                    record["text_feature"] = feature
            return records

        DatasetCatalog.register(name, loader)
        MetadataCatalog.get(name).set(json_file=ann, image_root=images, evaluator_type="coco")
    return list(splits)
