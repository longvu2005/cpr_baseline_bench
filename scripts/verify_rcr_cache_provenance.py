#!/usr/bin/env python3
"""Compare the RCR cache with frozen-model outputs before binding image digests."""
from __future__ import annotations

import argparse
from contextlib import chdir
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify_copy(index, paths, forward, source, destination, kind, runtime):
    import numpy as np
    import torch
    from PIL import Image
    from cpr_person.cache import sha256_file, atomic_file

    if source.resolve() == destination.resolve():
        raise ValueError(
            "Keep the original cache immutable; choose another output directory"
        )
    source_hash = sha256_file(source)
    hashes = [sha256_file(path) for path in paths]
    maximum = 0.0
    tolerance = {"rtol": 1e-3 if kind == "scene" else 1e-5,
                 "atol": 1e-3 if kind == "scene" else 1e-4}
    for i, path in enumerate(paths):
        if kind == "scene":
            expected = (index["global_features"][i].numpy(),)
        else:
            with Image.open(path) as image:
                if tuple(index["image_sizes"][i].tolist()) != image.size:
                    raise ValueError("Detection image dimensions differ")
            a, b = index["offsets"][i : i + 2].tolist()
            expected = tuple(index[key][a:b].numpy()
                             for key in ("boxes_pixel", "head_boxes_pixel", "head_valid"))
        output = forward(path)
        actual_tensors = (output,) if kind == "scene" else output
        for values, cached in zip(actual_tensors, expected, strict=True):
            actual = np.asarray(values)
            if actual.shape != cached.shape or not np.isfinite(actual).all():
                raise ValueError(f"Native {kind} tensor shape/values differ: {path}")
            try:
                if cached.dtype == np.bool_:
                    np.testing.assert_array_equal(actual, cached)
                else:
                    np.testing.assert_allclose(actual, cached, **tolerance)
                    maximum = max(maximum, float(np.abs(actual - cached).max(initial=0)))
            except AssertionError as error:
                raise ValueError(f"Native {kind} tensor differs from the cache: {path}") from error
    if (
        hashes != [sha256_file(path) for path in paths]
        or sha256_file(source) != source_hash
    ):
        raise RuntimeError("Source images/index changed during verification")
    result = {
        **index,
        "image_content_sha256": hashes,
        "image_verification": {
            "source_index_sha256": source_hash,
            "kind": kind,
            "all_original_tensors_compared": True,
            "num_images": len(paths),
            "max_absolute_error": maximum,
            "tolerance": tolerance,
            "runtime": runtime,
        },
    }
    with atomic_file(destination) as handle:
        torch.save(result, handle)
    return result["image_verification"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["rcr-repo", "rcr-final-dir", "image-root", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--detections", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not args.detections and not args.scene:
        parser.error("Supply --detections or --scene")
    sys.path.insert(0, str(args.rcr_repo.resolve() / "src"))
    import gc
    import torch
    from PIL import Image
    from rcr.common.data import load_rcr_inputs
    from cpr_person.rcr_cache import read_rcr_index
    from cpr_baselines.provenance import execution_identity
    from cpr_baselines.scene_protocol import checkpoint_path, assets, MODEL, REVISION

    data = load_rcr_inputs(args.rcr_final_dir, args.image_root)
    paths = [data.image_path(image_id) for image_id in data.gallery_ids]
    if args.detections:
        from rcr.common import bpjdet

        source = (
            args.detections / "index.pt"
            if args.detections.is_dir()
            else args.detections
        )
        index, _ = read_rcr_index(source)
        if index["image_ids"] != data.gallery_ids:
            raise ValueError("Detection gallery order differs")
        cfg = index["detector"]
        if index["source"] != {"commit": bpjdet.REVISION, "weights_sha256": bpjdet.SHA256}:
            raise ValueError("Use the same BPJDet-S source and weights as the packed index")
        bpjdet.validate_config(cfg)
        with chdir(args.rcr_repo.resolve()):
            model = bpjdet.load_model(args.device)

        @torch.inference_mode()
        def forward(path):
            with Image.open(path) as image:
                return bpjdet.detect_persons(model, image.convert("RGB"), args.device, cfg)

        print(
            verify_copy(
                index,
                paths,
                forward,
                source,
                args.output / "detections/index.pt",
                "detections",
                {**execution_identity(__file__), "detector_source": index["source"]},
            ),
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.scene:
        from transformers import AutoImageProcessor, SiglipVisionModel
        from cpr_baselines.siglip2 import LetterboxProcessor

        source = args.scene / "index.pt" if args.scene.is_dir() else args.scene
        if (source.parent / ".building").exists():
            raise ValueError("Scene cache is incomplete")
        index = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        if (
            index.get("layout") != "siglip2-roi-scene-v1"
            or index.get("format_version") not in (4, 5)
            or index["image_ids"] != data.gallery_ids
            or index.get("image_encoder")
            != {"model": MODEL, "revision": REVISION, "scene_size": [256, 256]}
            or index.get("global_dim") != 768
            or index.get("scene_dim") != 768
            or tuple(index.get("raw_patch_hw", ())) != (16, 16)
            or tuple(index.get("patch_hw", ())) != (8, 8)
            or not index.get("available", torch.ones(len(paths), dtype=torch.bool)).all()
        ):
            raise ValueError("Expected the complete native RCR HF scene cache")
        directory = checkpoint_path()
        identity = assets(directory)
        model = (
            SiglipVisionModel.from_pretrained(
                str(directory), local_files_only=True
            )
            .float()
            .to(args.device)
            .eval()
        )
        processor = LetterboxProcessor(AutoImageProcessor.from_pretrained(
            str(directory), local_files_only=True, use_fast=False))

        def forward(path):
            # RCR stores raw pooled globals; normalize only at retrieval time.
            with Image.open(path) as image:
                with torch.inference_mode():
                    return model(pixel_values=processor(image.convert("RGB"))["pixel_values"].to(args.device)).pooler_output[0].float().cpu().numpy()


        print(
            verify_copy(
                index,
                paths,
                forward,
                source,
                args.output / "scene/index.pt",
                "scene",
                {**execution_identity(__file__), "scene_assets": identity},
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
