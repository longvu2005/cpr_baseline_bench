"""Read and validate RCR's canonical packed BPJDet-S detections."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .cache import canonical_hash, sha256_file

RCR_DETECTION_ENV = "CPR_RCR_DETECTION_CACHE"
RCR_DETECTION_LAYOUT = "bpjdet-body-head-v3"
RCR_DETECTION_SOURCE = {
    "commit": "06821caaeb3daa7fc28867abd32685135ad2cbaf",
    "weights_sha256": "07fc13937ae8c530ebe45ec78e1646f7edd298796c7b84f33a87f8c3c83affa0",
}
RCR_DETECTOR = {
    "model": "BPJDet-S-CrowdHuman-head",
    "image_size": 1536,
    "body_threshold": 0.30,
    "head_threshold": 0.10,
    "body_iou": 0.60,
    "head_iou": 0.30,
    "head_inside": 0.60,
}


def rcr_index_path(*, required=False):
    value = os.environ.get(RCR_DETECTION_ENV)
    if not value:
        if required:
            raise ValueError(
                "RCR person baselines require --rcr-detection-cache or "
                f"{RCR_DETECTION_ENV} pointing to the completed BPJDet-S cache."
            )
        return None
    path = Path(value).expanduser().absolute()
    if path.is_dir():
        path /= "index.pt"
    if (path.parent / ".building").exists():
        raise ValueError(f"RCR detection cache is still building: {path.parent}")
    if path.name != "index.pt" or not path.is_file():
        raise FileNotFoundError(f"Missing RCR detection index: {path}")
    return path


def _rcr_cache_id(index):
    # Match rcr.common.detection._cache_id, including head metadata for integrity.
    identity = {key: index[key] for key in ("layout", "image_ids", "detector", "prompt")}
    digest = hashlib.sha256(json.dumps(
        identity,
        sort_keys=True, separators=(",", ":"),
    ).encode())
    digest.update(json.dumps(index["source"], sort_keys=True).encode())
    for key in ("image_sizes", "offsets", "boxes_pixel", "head_boxes_pixel", "head_valid"):
        array = index[key].contiguous().numpy()
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _valid_boxes(boxes, torch):
    return (
        isinstance(boxes, torch.Tensor) and boxes.dtype == torch.float32
        and boxes.ndim == 2 and boxes.shape[1] == 4
        and boxes.isfinite().all() and (boxes[:, 2:] > boxes[:, :2]).all()
    )


def read_rcr_index(path):
    import torch

    def stamp(stat):
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    path = Path(path)
    if (path.parent / ".building").exists():
        raise ValueError(f"RCR detection cache is still building: {path.parent}")
    before = stamp(path.stat())
    index = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if (not isinstance(index, dict) or index.get("layout") != RCR_DETECTION_LAYOUT
            or index.get("prompt") != "person"):
        raise ValueError(f"Expected a completed RCR {RCR_DETECTION_LAYOUT} index")
    if index.get("detector") != RCR_DETECTOR or index.get("source") != RCR_DETECTION_SOURCE:
        raise ValueError("RCR BPJDet-S settings, source or checkpoint differ from the benchmark")
    ids = index.get("image_ids")
    if (not isinstance(ids, list) or not ids
            or any(not isinstance(value, str) or not value for value in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid RCR detection gallery IDs")
    sizes, offsets, boxes = (index.get(key) for key in ("image_sizes", "offsets", "boxes_pixel"))
    if (not _valid_boxes(boxes, torch)
            or not isinstance(sizes, torch.Tensor) or sizes.dtype != torch.int64
            or sizes.shape != (len(ids), 2) or (sizes <= 0).any()
            or not isinstance(offsets, torch.Tensor) or offsets.dtype != torch.int64
            or offsets.shape != (len(ids) + 1,) or offsets[0] != 0
            or offsets[-1] != len(boxes) or (offsets.diff() < 0).any()):
        raise ValueError("Invalid RCR detection sizes, offsets or pixel boxes")
    heads, valid = index.get("head_boxes_pixel"), index.get("head_valid")
    if (not isinstance(heads, torch.Tensor) or heads.dtype != torch.float32 or heads.shape != boxes.shape
            or not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool or valid.shape != (len(boxes),)
            or heads[~valid].ne(0).any() or not _valid_boxes(heads[valid], torch)):
        raise ValueError("Invalid RCR head metadata in the packed detection index")
    if index.get("cache_id") != _rcr_cache_id(index):
        raise ValueError("RCR detection index differs from its recorded cache_id")
    provenance = {
        "layout": index["layout"],
        "source": index["source"],
        "cache_id": index["cache_id"],
        "index_sha256": sha256_file(path),
        "gallery_ids_sha256": canonical_hash(ids),
    }
    if before != stamp(path.stat()) or (path.parent / ".building").exists():
        raise RuntimeError("RCR detection cache changed while reading; retry with a completed index")
    return index, provenance
