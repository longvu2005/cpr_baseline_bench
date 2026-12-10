"""Validation selection for the two global SigLIP 2 fusion baselines."""

from pathlib import Path

import numpy as np

from benchmark_data import load_jsonl, split_paths, verify_manifest
from cpr_person.cache import atomic_json, read_json
from evaluate import score_validation
from .scene_encoder import gallery_fingerprint


def late_zscore(scores, self_indices, epsilon):
    import torch

    scores = torch.from_numpy(np.asarray(scores))
    indices = torch.as_tensor(self_indices, dtype=torch.long)
    if scores.shape[1] < 2 or not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("Late fusion needs a non-self gallery and a positive epsilon")
    if indices.shape != (len(scores),) or ((indices < 0) | (indices >= scores.shape[1])).any():
        raise ValueError("Late fusion requires one valid self index per query")
    valid = torch.ones_like(scores, dtype=torch.bool)
    valid.scatter_(1, indices[:, None], False)
    eligible = scores[valid].reshape(len(scores), scores.shape[1] - 1)
    if not torch.isfinite(eligible).all():
        raise ValueError("Non-self retrieval scores must be finite")
    mean = eligible.mean(-1, keepdim=True)
    std = eligible.std(-1, keepdim=True, unbiased=False).clamp_min(epsilon)
    return ((scores - mean) / std).masked_fill(~valid, 0.0).numpy()


def mix_early_scores(image_scores, text_scores, image_features, text_features, image_weight):
    """Mix branch dot products using the norm of the fused query, as in RCR."""
    import torch

    image = torch.from_numpy(np.asarray(image_scores))
    text = torch.from_numpy(np.asarray(text_scores))
    qi = torch.from_numpy(np.asarray(image_features))
    qt = torch.from_numpy(np.asarray(text_features))
    text_weight = 1.0 - image_weight
    norm = (image_weight * qi + text_weight * qt).norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return ((image_weight * image + text_weight * text) / norm).numpy()


def select_image_weight(image_scores, text_scores, gallery, queries, grid, *, early_features=None):
    trials = []
    for weight in grid:
        if early_features is None:
            mixed = weight * image_scores + (1.0 - weight) * text_scores
        else:
            mixed = mix_early_scores(image_scores, text_scores, *early_features, weight)
        trials.append({"image_weight": weight, **score_validation(mixed, gallery, queries)})
    best = max(trials, key=lambda row: (row["checkpoint_score"], -abs(row["image_weight"] - 0.5), -row["image_weight"]))
    return best["image_weight"], best["Full-mAP"], trials


def tune_fusion(root, cfg, output, device, encode_validation, *, epsilon=None):
    """Freeze alpha from complete val, then reuse the record on the same inputs."""
    gallery_path, query_path = split_paths(root, "val")
    validation = verify_manifest(root, "val")["fingerprint"]
    gallery = load_jsonl(gallery_path)
    grid = sorted({float(weight) for weight in cfg["tuning"]["image_weights"]})
    if grid != [i/20 for i in range(21)]:
        raise ValueError("Early/late fusion must use exactly 21 weights from 0 to 1")
    # Same images and model must define both the val feature cache and lock.
    features = gallery_fingerprint(cfg["model"]["checkpoint"], gallery_path, cfg["model"]["name"])
    fingerprint = {
        "schema": "siglip2-base-fusion-v1",
        "metric": "checkpoint_score",
        "gallery_features": features,
        "method": cfg["method"],
        "encoder_device": device.type,
        "runtime": cfg["runtime"],
        "validation_fingerprint": validation,
        "image_weights": grid,
        "epsilon": epsilon,
    }
    result_path = Path(output) / "tuning.json"
    record = read_json(result_path)
    if (
        isinstance(record, dict)
        and record.get("fingerprint") == fingerprint
        and record.get("image_weight") in grid
    ):
        return record

    import torch

    queries = load_jsonl(query_path)
    gallery_features, text_features = encode_validation(
        gallery, queries, features
    )
    gallery_index = {row["image_id"]: index for index, row in enumerate(gallery)}
    self_indices = np.asarray([gallery_index[query["image_id"]] for query in queries])
    shape = (len(queries), len(gallery))
    image_scores, text_scores = np.empty(shape, np.float32), np.empty(shape, np.float32)
    gallery_tensor = torch.from_numpy(np.asarray(gallery_features)).to(device)
    batch_size = int(cfg["runtime"]["score_batch_size"])
    for start in range(0, len(queries), batch_size):
        stop = min(start + batch_size, len(queries))
        refs = gallery_tensor[self_indices[start:stop]]
        texts = torch.from_numpy(text_features[start:stop]).to(device)
        image_scores[start:stop] = (refs @ gallery_tensor.T).cpu().numpy()
        text_scores[start:stop] = (texts @ gallery_tensor.T).cpu().numpy()
    early_features = None
    if epsilon is not None:
        image_scores = late_zscore(image_scores, self_indices, epsilon)
        text_scores = late_zscore(text_scores, self_indices, epsilon)

    else:
        early_features = (gallery_features[self_indices], text_features)
    weight, score, trials = select_image_weight(
        image_scores, text_scores, gallery, queries, grid, early_features=early_features,
    )
    if verify_manifest(root, "val")["fingerprint"] != validation:
        raise RuntimeError("Validation manifests changed during fusion selection")
    record = {
        "split": "val",
        "metric": "checkpoint_score",
        "image_weight": weight,
        "text_weight": 1.0 - weight,
        "validation_full_map": score,
        "fingerprint": fingerprint,
        "trials": trials,
    }
    atomic_json(result_path, record)
    return record
