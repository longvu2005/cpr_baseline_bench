import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cpr_person.cache import sha256_file
from cpr_person.detection import crop_person, detection_fingerprint, get_detections
from cpr_person.protocol import PERSON_METHODS


def test_projection_reuses_shared_cache(toy_protocol):
    cfg, gallery, _, manifest, _, calls, _ = toy_protocol
    first = get_detections(gallery, manifest, cfg=cfg)
    second = get_detections(gallery, manifest, cfg={**cfg, "setmatch": {"unmatched": -123}})
    assert not first.cache_hit and second.cache_hit and len(calls) == 1
    assert first.path == second.path
    np.testing.assert_array_equal(first.boxes, second.boxes)
    assert second.candidates()[1][0].fallback


def test_gallery_order_is_part_of_projection_and_matches_manifest(toy_protocol):
    _, gallery, _, manifest, _, _, _ = toy_protocol
    before = detection_fingerprint(manifest)
    manifest.write_text("".join(json.dumps(r) + "\n" for r in reversed(gallery)))
    assert detection_fingerprint(manifest) != before
    with pytest.raises(ValueError, match="complete ordered manifest"):
        get_detections(gallery, manifest)


def test_projection_corruption_is_detected_and_rebuilt(toy_protocol):
    _, gallery, _, manifest, _, calls, _ = toy_protocol
    first = get_detections(gallery, manifest)
    first.path.write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="cache guard"):
        get_detections(gallery, manifest, require_cache=True)
    result = get_detections(gallery, manifest)
    assert len(calls) == 2 and result.boxes.shape == (3, 4)


def test_read_only_root_is_consumed_without_writes(toy_protocol, monkeypatch, tmp_path):
    _, gallery, _, manifest, _, calls, _ = toy_protocol
    first = get_detections(gallery, manifest)
    monkeypatch.setenv("CPR_SHARED_CACHE_ROOT", str(tmp_path / "writable"))
    monkeypatch.setenv("CPR_SHARED_CACHE_READ_ROOTS", str(tmp_path / "shared"))
    result = get_detections(gallery, manifest, require_cache=True)
    assert result.path == first.path and len(calls) == 1
    assert not (tmp_path / "writable").exists()


def test_no_detection_fallback_must_cover_the_full_image(toy_protocol):
    _, gallery, _, manifest, _, _, _ = toy_protocol
    result = get_detections(gallery, manifest)
    result.boxes[-1] = [0, 0, 10, 10]
    with pytest.raises(ValueError, match="full-image"):
        result.validate(2)


def test_fractional_pil_crop_preserves_out_of_frame_padding():
    image = Image.fromarray(np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3))
    box = (-1.25, 2.5, 10.5, 18.75)
    got = crop_person(image, box)
    np.testing.assert_array_equal(got, image.crop(box))
    assert got.size == (11, 17)
    assert not np.any(np.asarray(got)[:, 0])


@pytest.mark.parametrize("method", sorted(PERSON_METHODS | {"clip_image"}))
def test_runner_requires_rcr_index_for_person_methods(tmp_path, monkeypatch, method):
    import run_baseline as runner

    directory = tmp_path / "methods" / method
    directory.mkdir(parents=True)
    for name in ("config.yaml", "requirements.txt", "run.py", "download_checkpoint.py"):
        (directory / name).touch()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "verify_manifest", lambda *args: {
        "fingerprint": {}, "rcr_split_sha256": "f" * 64,
    })
    monkeypatch.setattr(runner, "ensure_gallery_layout", lambda *a, **kw: tmp_path / "gallery")
    monkeypatch.setattr(runner, "describe_gallery_link", lambda *args: "test gallery")
    events = []
    monkeypatch.setattr("cpr_baselines.scene_runtime.prepare_runtime", lambda **kw: events.append("shared"))
    monkeypatch.setattr("cpr_baselines.preflight.require_readiness", lambda *args: {})
    index = tmp_path / "index.pt"
    monkeypatch.delenv("CPR_RCR_DETECTION_CACHE", raising=False)

    def detection_index(*, required):
        assert required
        events.append("rcr index")
        return index

    def native(**kwargs):
        events.append("native")
        if method in PERSON_METHODS:
            assert os.environ["CPR_RCR_DETECTION_CACHE"] == str(index)
        return "/native/bin/python", {}

    monkeypatch.setattr(runner, "rcr_index_path", detection_index)
    monkeypatch.setattr("baseline_environment.prepare_method_python", native)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "run_checkpoint_step", lambda *a, **kw: False)
    runner.run_pipeline(runner.MethodSpec(method, directory), False, True)
    assert events == (["rcr index", "shared", "native"] if method in PERSON_METHODS else ["shared", "native"])


def test_changed_rcr_index_invalidates_localization_and_fafa_features(toy_protocol, tmp_path):
    import hashlib

    from cpr_person.adapter import load_person_context
    from cpr_person.fafa_text import PROPOSED_TEXT_POLICY
    from cpr_person.rcr_cache import rcr_index_path
    from test_person_integrations import ROOT, function

    _, gallery, queries, gm, qm, _, _ = toy_protocol
    first = load_person_context(gallery, queries, gm, qm, "cpu")
    rcr_index_path(required=True).write_bytes(b"updated index identity")
    second = load_person_context(gallery, queries, gm, qm, "cpu")
    assert first.detections.path != second.detections.path
    assert first.localization.path != second.localization.path

    build = function("methods/published/fafa_setmatch/run.py", "build_stage_caches", {
        "hashlib": hashlib, "json": json, "ROOT": ROOT, "sha256_file": sha256_file,
        "PROPOSED_TEXT_POLICY": PROPOSED_TEXT_POLICY, "resolve_config_path": Path,
        "execution_identity": lambda _: "same-runtime",
        "checkpoint_identity": lambda _: "same-native-checkpoint",
    })
    native = {"checkpoint": {"path": "unchanged.pt", "max_txt_len": 128}, "source": {"commit": "unchanged"}}
    before = build(native, gm, qm, tmp_path, first)[1]["keys"]
    after = build(native, gm, qm, tmp_path, second)[1]["keys"]
    for stage in ("gallery_features", "query_features", "component_scores"):
        assert before[stage] != after[stage]
