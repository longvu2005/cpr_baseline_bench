"""Pinned SigLIP 2 Base image/text feature contract shared with Proposed."""

from __future__ import annotations

import os
from pathlib import Path
import re

from cpr_person.cache import resolve, read_json, sha256_file, canonical_hash

MODEL = "google/siglip2-base-patch16-256"
REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
DIM = 768
IMAGE_SIZE = 256
WEIGHTS_SHA256 = "6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863"
TEXT_POLICY = {
    "version": "siglip2-native-pooled-v1",
    "model": MODEL,
    "revision": REVISION,
    "tokenizer": "fast, add_special_tokens=False, truncation=False",
    "blocks": "63 content tokens + EOS(1), right-padded with 0 to 64",
    "pooling": "pooler_output per block, sum weighted by length incl. EOS, L2",
    "dtype": "float32",
    "empty_text": "zero vector",
}
REQUIRED_FILES = {
    "model.safetensors", "config.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
}
SPEC = {
    "version": "rcr-siglip2-base-features-v1",
    "model": MODEL,
    "revision": REVISION,
    "scene_size": [IMAGE_SIZE, IMAGE_SIZE],
    "global_dim": DIM,
    "numerics": "seed=0; deterministic; float32 matmul=highest",
    "dtype": "float32",
    "image": "RGB stored pixels; aspect-preserving BICUBIC black letterbox; slow processor do_resize=False",
    "text": TEXT_POLICY,
    "pooling": "native pooler_output; L2 normalization",
    "proposed_learned_layers": False,
}


def checkpoint_path(value=None):
    return resolve(
        os.environ.get("CPR_SHARED_ENCODER_CHECKPOINT")
        or value
        or "checkpoints/siglip2/base-patch16-256"
    )


def check_config(cfg):
    if cfg.get("name") != MODEL or cfg.get("revision") != REVISION:
        raise ValueError("Use the pinned SigLIP 2 Base/16-256 from RCR Proposed")
    return checkpoint_path(cfg.get("checkpoint"))


def assets(directory):
    directory = checkpoint_path(directory)
    marker = read_json(directory / "prepared.json")
    if (
        not isinstance(marker, dict)
        or marker.get("protocol") != SPEC
        or not marker.get("files")
    ):
        raise RuntimeError(
            f"Missing or stale prepared SigLIP 2 checkpoint: {directory}; run checkpoint preparation"
        )
    names = [item["path"] for item in marker["files"]]
    if len(names) != len(set(names)) or not REQUIRED_FILES <= set(names):
        raise ValueError("Incomplete SigLIP 2 snapshot inventory")
    for item in marker["files"]:
        path = Path(item["path"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid snapshot path")
        path = directory / path
        if (
            not path.is_file()
            or path.stat().st_size != item["size"]
            or sha256_file(path) != item["sha256"]
        ):
            raise RuntimeError(f"Scene checkpoint asset changed: {path}")
    weights = next(item for item in marker["files"] if item["path"] == "model.safetensors")
    if weights["sha256"] != WEIGHTS_SHA256:
        raise ValueError("SigLIP 2 weights differ from the pinned Proposed checkpoint")
    digest = canonical_hash({"protocol": SPEC, "files": marker["files"]})
    if digest != marker.get("assets_sha256"):
        raise ValueError("SigLIP 2 snapshot inventory digest differs")
    return {"protocol": SPEC, "assets_sha256": digest}


def require_scene_run(run):
    value = run.get("shared_encoder")

    def digest(x):
        return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)

    if (
        not isinstance(value, dict)
        or value.get("protocol") != SPEC
        or not digest(value.get("assets_sha256"))
        or not digest(value.get("implementation_sha256"))
        or not isinstance(value.get("runtime"), dict)
        or not digest(value["runtime"].get("environment_sha256"))
        or run.get("shared_encoder_sha256") != value["assets_sha256"]
    ):
        raise RuntimeError(
            "Rerun with pinned SigLIP 2 Base/16-256 and the current shared runtime"
        )
    return value
