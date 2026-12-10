"""Run pinned SigLIP 2 forwards independently of native method dependencies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cpr_person.cache import atomic_json, canonical_hash, sha256_file
from .scene_protocol import MODEL, REVISION, SPEC, REQUIRED_FILES, DIM, assets, checkpoint_path
from .siglip2 import Siglip2Encoder
from .provenance import runtime_identity


def prepare(directory, force=False):
    from huggingface_hub import snapshot_download

    directory = checkpoint_path(directory)
    if not force:
        try:
            assets(directory)
            return
        except (RuntimeError, ValueError, OSError):
            pass
    directory.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL, revision=REVISION, local_dir=str(directory),
        allow_patterns=sorted(REQUIRED_FILES), force_download=force,
    )
    files = [
        {"path": name, "size": (directory / name).stat().st_size,
         "sha256": sha256_file(directory / name)}
        for name in sorted(REQUIRED_FILES)
    ]
    marker = {"protocol": SPEC, "files": files}
    atomic_json(directory / "prepared.json", {**marker, "assets_sha256": canonical_hash(marker)})
    assets(directory)


def encode(request, *, image_model=None, text_model=None, processor=None, tokenizer=None):
    values, batch = request["inputs"], int(request["batch_size"])
    if not values or batch < 1:
        raise ValueError("Expected non-empty public inputs and positive batch size")
    model = Siglip2Encoder(
        request["checkpoint"], request["device"], image_model=image_model,
        text_model=text_model, processor=processor, tokenizer=tokenizer,
    )
    if request["kind"] in {"images", "crops"}:
        chunks = []
        for start in range(0, len(values), batch):
            images = []
            for value in values[start:start + batch]:
                path = value["path"] if request["kind"] == "crops" else value
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    images.append(rgb.crop(tuple(value["box"]))
                                  if request["kind"] == "crops" else rgb)
            chunks.append(model.images(images, batch).numpy())
        result = np.concatenate(chunks)
    elif request["kind"] == "texts":
        result = model.texts(values, batch).numpy()
    else:
        raise ValueError("Expected images, crops or texts")
    if result.shape != (len(values), DIM) or not np.isfinite(result).all():
        raise ValueError("Invalid native SigLIP 2 embeddings")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.force)
        return
    if not args.request:
        parser.error("Supply --prepare or --request")
    request = json.loads(Path(args.request).read_text())
    if (request["assets"] != assets(request["checkpoint"])
            or request["runtime"] != runtime_identity()):
        raise RuntimeError("Shared encoder assets/runtime differ from the parent fingerprint")
    with Path(request["output"]).open("wb") as handle:
        np.save(handle, encode(request), allow_pickle=False)


if __name__ == "__main__":
    main()
