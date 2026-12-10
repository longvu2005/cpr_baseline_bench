"""Canonical detections, ordered crops and explicitly flagged fallbacks."""
from __future__ import annotations

import os
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from benchmark_data import gallery_image_digest, load_jsonl
from . import PROTOCOL_VERSION
from .cache import ROOT, StageCache, atomic_file, cache_lock, read_json, resolve, sha256_file
from .rcr_cache import RCR_DETECTION_LAYOUT, read_rcr_index, rcr_index_path

PROTOCOL_PATH = Path(__file__).with_name("protocol.yaml")


def protocol_config():
    cfg = yaml.safe_load(PROTOCOL_PATH.read_text())
    from cpr_baselines.scene_protocol import checkpoint_path
    cfg["selector"]["checkpoint"] = str(checkpoint_path(cfg["selector"]["checkpoint"]))
    if cfg["selector"].get("calibration_receipt"):
        cfg["selector"]["calibration_sha256"] = sha256_file(resolve(cfg["selector"]["calibration_receipt"]))
    return cfg


def image_path(row):
    # Only the public manifest path is consumed; no annotations are consulted.
    return resolve(row["path"])


def read_rgb(path):
    # Match the original pixel orientation used by the RCR cache builder.
    with Image.open(path) as image:
        return image.convert("RGB")


def crop_person(image, box):
    # RCR Proposed calls PIL.Image.crop on the original floating pixel box.
    # PIL rounds each edge (ties to even) and pads out-of-image pixels with zero.
    return image.crop(tuple(float(value) for value in box))


@dataclass(frozen=True)
class BoxCandidate:
    box: tuple[float, float, float, float]
    score: float
    fallback: bool = False


@dataclass
class Detections:
    offsets: np.ndarray
    boxes: np.ndarray
    confidences: np.ndarray
    fallback: np.ndarray
    image_sizes: np.ndarray
    fingerprint: dict
    path: Path | None = None
    cache_hit: bool = False
    gallery_manifest: Path | None = None

    def candidates(self):
        return [[BoxCandidate(tuple(self.boxes[j].tolist()), float(self.confidences[j]), bool(self.fallback[j]))
                 for j in range(int(start), int(end))]
                for start, end in zip(self.offsets[:-1], self.offsets[1:])]

    def validate(self, gallery_count):
        if (self.offsets.shape != (gallery_count + 1,) or self.offsets.dtype.kind not in "iu"
                or self.offsets[0] != 0 or np.any(np.diff(self.offsets) < 1)
                or self.boxes.shape != (int(self.offsets[-1]), 4)
                or self.confidences.shape != (len(self.boxes),)
                or self.fallback.shape != (len(self.boxes),) or self.fallback.dtype != np.bool_
                or self.image_sizes.shape != (gallery_count, 2)
                or not np.isfinite(self.boxes).all() or not np.isfinite(self.confidences).all()
                or np.any(self.image_sizes < 1)
                or np.any(self.boxes[:, 2:] <= self.boxes[:, :2])):
            raise ValueError("Invalid canonical detection arrays")
        protocol = self.fingerprint.get("protocol", {})
        if (protocol.get("backend") != "rcr_detection_cache"
                or self.fingerprint.get("rcr_cache", {}).get("layout") != RCR_DETECTION_LAYOUT):
            raise ValueError("Retired/noncanonical person detector cache")
        for gi, (start, end) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            width, height = self.image_sizes[gi]
            b, f, scores = self.boxes[start:end], self.fallback[start:end], self.confidences[start:end]
            if np.any(f):
                if len(b) != 1 or not np.array_equal(b[0], [0, 0, width, height]) or scores[0] != -1:
                    raise ValueError("No-detection fallback must be one flagged full-image candidate")
            elif not np.all(scores == 1):
                raise ValueError("RCR body boxes have a fixed eligibility marker of 1")


def detection_array_sha256(detections):
    digest = hashlib.sha256()
    for name in ("offsets", "boxes", "confidences", "fallback", "image_sizes"):
        array = getattr(detections, name)
        digest.update(str((name, array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _rcr_source(manifest, gallery):
    canonical = manifest in {ROOT / "data" / split / "gallery.jsonl" for split in ("val", "test")}
    index, provenance = read_rcr_index(rcr_index_path(required=True))
    if canonical:
        data = read_json(ROOT / "data" / "manifest.json") or {}
        expected = data.get("rcr_gallery_ids_sha256")
        if expected is None:
            raise ValueError("Reimport the complete RCR final data with prepare_data.py")
        if provenance["gallery_ids_sha256"] != expected:
            raise ValueError("RCR detection gallery IDs/order differ from the imported final dataset")
    provenance["image_binding"] = bind_rcr_images(
        index["image_ids"], index.get("image_content_sha256"), gallery)
    return index, provenance


def bind_rcr_images(image_ids, hashes, rows):
    """Bind RCR boxes to the current split images.

    RCR's builder stores ordered IDs and original sizes, not image digests; its
    FAFA and Proposed readers trust those immutable IDs. The same contract is
    used here: every row must be indexed, and projection checks each size.
    Current bytes enter the fingerprint separately. Digests written by a
    patched builder are verified when present.
    """
    known = set(image_ids)
    if any(row["image_id"] not in known for row in rows):
        raise ValueError("A split image is absent from the RCR detection index")
    if hashes is None:
        return "rcr_ids_and_image_sizes"
    if not isinstance(hashes, list) or len(hashes) != len(image_ids):
        raise ValueError("Invalid build-time image digests in the RCR detection index")
    mapping = dict(zip(image_ids, hashes, strict=True))
    for row in rows:
        if mapping[row["image_id"]] != sha256_file(image_path(row)):
            raise ValueError("RCR detections were built from different image bytes")
    return "build_time_sha256"


def _detection_fingerprint(gallery_manifest, gallery, cfg, index, provenance):
    return {
        "adapter_version": PROTOCOL_VERSION, "gallery_manifest_sha256": sha256_file(gallery_manifest),
        "gallery_image_content_sha256": gallery_image_digest(ROOT, gallery), "image": cfg["image"],
        "processing": {
            "boxes": "RCR boxes_pixel body slots in original float32 xyxy and per-image order",
            "confidence": "1 for RCR accepted boxes, -1 for a full-image fallback",
            "zero_detections": "one flagged full-image candidate, as in RCR FAFA",
        },
        "protocol": {**index["detector"], "backend": "rcr_detection_cache", "text_prompt": index["prompt"]},
        "rcr_cache": provenance,
    }


def detection_fingerprint(gallery_manifest, cfg=None):
    manifest = resolve(gallery_manifest)
    gallery = load_jsonl(manifest)
    return _detection_fingerprint(manifest, gallery, cfg or protocol_config(), *_rcr_source(manifest, gallery))


def project_rcr_detections(index, gallery, fingerprint):
    by_id = {image_id: i for i, image_id in enumerate(index["image_ids"])}
    offsets, boxes, confidences, fallback, sizes = [0], [], [], [], []
    for row in gallery:
        image_id = row["image_id"]
        if image_id not in by_id:
            raise ValueError(f"Image {image_id} is absent from the RCR detection index")
        i = by_id[image_id]
        size = tuple(index["image_sizes"][i].tolist())
        with Image.open(image_path(row)) as image:
            if image.size != size:
                raise ValueError(f"Image {image_id} size differs from the RCR detection index")
        start, end = index["offsets"][i:i + 2].tolist()
        if start < end:
            boxes.extend(index["boxes_pixel"][start:end].tolist())
            confidences.extend([1.0] * (end - start))
            fallback.extend([False] * (end - start))
        else:
            boxes.append([0, 0, *size])
            confidences.append(-1.0)
            fallback.append(True)
        offsets.append(len(boxes))
        sizes.append(size)
    result = Detections(
        np.asarray(offsets, dtype=np.int64),
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(confidences, dtype=np.float32),
        np.asarray(fallback, dtype=bool),
        np.asarray(sizes, dtype=np.int64).reshape(-1, 2),
        fingerprint,
    )
    result.validate(len(gallery))
    return result


def save_detections(cache, detections):
    path = cache.directory / "persons.npz"
    with atomic_file(path) as handle:
        np.savez_compressed(handle, offsets=detections.offsets, boxes=detections.boxes,
                            confidences=detections.confidences, fallback=detections.fallback,
                            image_sizes=detections.image_sizes)
    cache.seal(path)
    detections.path = path
    return detections


def load_detections(cache, gallery_count):
    path = cache.find("persons.npz")
    if path is None:
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            result = Detections(**{name: np.array(data[name]) for name in
                ("offsets", "boxes", "confidences", "fallback", "image_sizes")},
                fingerprint=cache.fingerprint, path=path, cache_hit=True)
        result.validate(gallery_count)
        return result
    except (OSError, ValueError, KeyError, EOFError):
        return None


def get_detections(gallery, gallery_manifest, *, require_cache=False, cfg=None):
    manifest = resolve(gallery_manifest)
    rows = load_jsonl(manifest)
    if [(r["image_id"], r["path"]) for r in gallery] != [(r["image_id"], r["path"]) for r in rows]:
        raise ValueError("In-memory gallery differs from the complete ordered manifest")
    index, provenance = _rcr_source(manifest, rows)
    fingerprint = _detection_fingerprint(manifest, rows, cfg or protocol_config(), index, provenance)
    cache = StageCache("detections", fingerprint)
    result = load_detections(cache, len(gallery))
    if result is not None:
        result.gallery_manifest = manifest
        return result
    if require_cache or os.environ.get("CPR_REQUIRE_SHARED_CACHE") == "1":
        raise RuntimeError(f"No verified shared body-box projection for {cache.key}; cache guard is enabled")
    with cache_lock(cache.directory):
        result = load_detections(cache, len(gallery))
        if result is None:
            result = project_rcr_detections(index, rows, fingerprint)
            save_detections(cache, result)
    result.gallery_manifest = manifest
    return result
