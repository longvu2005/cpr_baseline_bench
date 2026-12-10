from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pytest
from PIL import Image

from cpr_person.cache import sha256_file
from cpr_person import detection
from cpr_person.detection import protocol_config
from cpr_person.localization import get_localization


@pytest.fixture
def legacy_rcr():
    root = Path(os.environ.get("CPR_TEST_RCR_LEGACY_REPO",
                               os.environ.get("CPR_TEST_RCR_REPO", "/nonexistent")))
    if not (root / "src/rcr/baselines/fafa_adapter.py").is_file():
        if "CPR_TEST_RCR_LEGACY_REPO" in os.environ:
            pytest.fail("CPR_TEST_RCR_LEGACY_REPO lacks the historical FAFA adapter")
        pytest.skip("Set CPR_TEST_RCR_LEGACY_REPO for historical adapter parity")
    return root.resolve()


class ToySelector:
    def __init__(self):
        self.image_calls = self.text_calls = 0

    def images(self, images):
        self.image_calls += 1
        features = np.asarray([np.asarray(image).mean(axis=(0,1)) for image in images], dtype=np.float32)
        return features / np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)

    def texts(self, texts):
        self.text_calls += 1
        vectors = {"red": [1,0,0], "green": [0,1,0], "blue": [0,0,1], "group": [1,1,0]}
        features = np.asarray([vectors[t] for t in texts], dtype=np.float32)
        return features / np.linalg.norm(features,axis=1,keepdims=True)


@pytest.fixture
def toy_protocol(tmp_path,monkeypatch):
    monkeypatch.setenv("CPR_SHARED_CACHE_ROOT",str(tmp_path/"shared"))
    monkeypatch.delenv("CPR_SHARED_CACHE_READ_ROOTS",raising=False)
    monkeypatch.delenv("CPR_RCR_DETECTION_CACHE", raising=False)
    cfg=protocol_config()
    checkpoint = tmp_path / "selector.pt"
    checkpoint.write_bytes(b"test selector checkpoint")
    cfg["selector"]["checkpoint"] = str(checkpoint)
    monkeypatch.setattr("cpr_person.localization.selector_assets", lambda cfg: {"assets_sha256": sha256_file(Path(cfg["checkpoint"]))})
    a=Image.new("RGB",(40,30),"red");a.paste(Image.new("RGB",(20,30),(0,255,0)),(20,0))
    a.save(tmp_path/"a.png");Image.new("RGB",(40,30),"blue").save(tmp_path/"b.png")
    gallery=[{"image_id":"a","path":str(tmp_path/"a.png"),"person_ids":["oracle"]},
             {"image_id":"b","path":str(tmp_path/"b.png"),"person_ids":["oracle"]}]
    def subject(text):return {"select_text":text,"modify_text":"new clothes","identity_ids":["GT"]}
    queries=[{"image_id":"a","subjects":[subject("group")],"case":"INDIVIDUAL","target_ids":["wrong"]},
             {"image_id":"b","subjects":[subject("red"),subject("green")],"case":"GROUP"},
             {"image_id":"a","subjects":[subject("red"),subject("green"),subject("group")],"case":"RELATIONAL"}]
    gm,qm=tmp_path/"gallery.jsonl",tmp_path/"queries.jsonl"
    gm.write_text("".join(json.dumps(row)+"\n" for row in gallery))
    qm.write_text("".join(json.dumps(row)+"\n" for row in queries))
    # Keep generic selector/matching tests independent of Torch serialization.
    # The packed format and its content ID are covered with real indexes separately.
    from cpr_person.cache import canonical_hash
    from cpr_person.rcr_cache import RCR_DETECTION_LAYOUT, RCR_DETECTION_SOURCE, RCR_DETECTOR

    path = tmp_path / "toy" / "index.pt"
    path.parent.mkdir()
    path.write_bytes(b"test index identity")
    monkeypatch.setenv("CPR_RCR_DETECTION_CACHE", str(path))
    index = {
        "layout": RCR_DETECTION_LAYOUT, "prompt": "person", "detector": RCR_DETECTOR,
        "image_ids": ["a", "b"], "image_sizes": np.array([[40, 30], [40, 30]]),
        "offsets": np.array([0, 2, 2]),
        "boxes_pixel": np.array([[0, 0, 20, 30], [20, 0, 40, 30]], np.float32),
    }
    read_index = detection.read_rcr_index

    def read(path_arg):
        if path_arg != path:
            return read_index(path_arg)
        return index, {
            "layout": RCR_DETECTION_LAYOUT, "source": RCR_DETECTION_SOURCE,
            "index_sha256": sha256_file(path), "cache_id": "a" * 64,
            "gallery_ids_sha256": canonical_hash(index["image_ids"]),
        }

    calls = []
    project = detection.project_rcr_detections

    def project_boxes(*args):
        calls.append(1)
        return project(*args)

    monkeypatch.setattr(detection, "read_rcr_index", read)
    monkeypatch.setattr(detection, "project_rcr_detections", project_boxes)
    selector=ToySelector()
    def detections(rows,path,**kwargs):
        return detection.get_detections(rows,path,cfg=cfg,**kwargs)
    def localization(qs,path,rows,d,device):
        return get_localization(qs,path,rows,d,device,cfg=cfg,selector=selector)
    monkeypatch.setattr("cpr_person.adapter.get_detections",detections)
    monkeypatch.setattr("cpr_person.adapter.get_localization",localization)
    return cfg,gallery,queries,gm,qm,calls,selector


@pytest.fixture
def write_benchmark_views():
    from benchmark_data import DATA_PROTOCOL, SPLITS, manifest_fingerprint, split_paths

    def write(root, gallery, queries, *, val_gallery=(), val_queries=()):
        metadata = {"protocol": DATA_PROTOCOL, "rcr_version": "fixture", "splits": {}}
        rows_by_split = {"test": (gallery, queries), "val": (val_gallery, val_queries)}
        for split in SPLITS:
            rows = rows_by_split[split]
            for path, entries in zip(split_paths(root, split), rows, strict=True):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(row) + "\n" for row in entries))
            metadata["splits"][split] = {
                "fingerprint": manifest_fingerprint(root, split),
                "num_gallery": len(rows[0]),
                "num_queries": len(rows[1]),
            }
        (root / "data" / "manifest.json").write_text(json.dumps(metadata))

    return write


@pytest.fixture
def rcr_detection_index(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    from cpr_person.rcr_cache import (
        RCR_DETECTION_LAYOUT, RCR_DETECTION_SOURCE, RCR_DETECTOR, _rcr_cache_id,
    )

    def write(ids, boxes, offsets, *, heads=None, head_valid=None, sizes=None, hashes=None):
        path = tmp_path / "rcr-detections" / "index.pt"
        path.parent.mkdir(exist_ok=True)
        bodies = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        index = {
            "layout": RCR_DETECTION_LAYOUT, "prompt": "person", "detector": RCR_DETECTOR,
            "source": RCR_DETECTION_SOURCE,
            "image_ids": ids, "image_sizes": torch.tensor(sizes or [[40, 30]] * len(ids)),
            "offsets": torch.tensor(offsets),
            "boxes_pixel": bodies,
            "head_boxes_pixel": torch.zeros_like(bodies) if heads is None else torch.tensor(heads, dtype=torch.float32),
            "head_valid": torch.tensor([False] * len(bodies) if head_valid is None else head_valid, dtype=torch.bool),
        }
        if hashes is not None:
            index["image_content_sha256"] = hashes
        index["cache_id"] = _rcr_cache_id(index)
        torch.save(index, path)
        monkeypatch.setenv("CPR_RCR_DETECTION_CACHE", str(path.parent))
        return path

    return write
