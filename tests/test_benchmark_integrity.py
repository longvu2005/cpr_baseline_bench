"""Regressions for score provenance, public inputs and completed-run status."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

import build_tables
import evaluate
import run_baseline
from benchmark_data import gallery_image_digest, manifest_fingerprint
from cpr_person.cache import atomic_json, canonical_hash, sha256_file
from cpr_person.protocol import require_score_artifact

ROOT = Path(__file__).resolve().parents[1]


def functions(path, names, namespace=None):
    tree = ast.parse((ROOT / path).read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in names]
    assert len(nodes) == len(names)
    ns = {'np': np, 'Path': Path, 'Any': object, 'Sequence': list,
          'progress_bar': lambda values, **_: values, **(namespace or {})}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec',
                 dont_inherit=False), ns)
    return ns


def test_scene_cache_tracks_same_size_image_changes_with_preserved_mtime(tmp_path, monkeypatch):
    from cpr_baselines import scene_encoder
    monkeypatch.setattr(scene_encoder, 'verify_scene_encoder', lambda *_: 'a'*64)
    monkeypatch.setattr(scene_encoder, 'scene_identity', lambda *_: {'assets_sha256':'a'*64})
    monkeypatch.setattr(scene_encoder, 'ROOT', tmp_path)
    image = tmp_path / 'image'; image.write_bytes(b'old pixels')
    checkpoint = tmp_path / 'clip.pt'; checkpoint.write_bytes(b'checkpoint')
    gallery = tmp_path / 'gallery.jsonl'
    gallery.write_text(json.dumps({'image_id': 'i', 'path': 'image'}) + '\n')
    before = image.stat()
    first = scene_encoder.gallery_fingerprint(checkpoint, gallery, 'ViT-B/32')
    image.write_bytes(b'new pixels')
    os.utime(image, ns=(before.st_atime_ns, before.st_mtime_ns))
    second = scene_encoder.gallery_fingerprint(checkpoint, gallery, 'ViT-B/32')
    assert image.stat().st_size == before.st_size
    assert first != second


def test_wiser_verifier_excludes_reference_before_top_k_and_refinement(tmp_path):
    calls = []
    gallery = [{'image_id': name, 'path': tmp_path / name} for name in ('self', 'a', 'b')]
    query = {'image_id': 'self', 'text': 'red jacket'}
    cfg = {'wiser': {'topk_per_path': 2, 'confidence_threshold': .7},
           'adaptation': {'query_text_field': 'text'}, 'cache': {'verifier_dir': str(tmp_path)}}
    def score(reference, instruction, candidate):
        calls.append(candidate)
        return .9 if candidate.name == 'self' else .2
    ns = functions('methods/published/wiser/run.py',
                   ['eligible_top', 'verify_candidates'], {
        'verify_cache_path': lambda *_: tmp_path / 'verify.jsonl',
        'gallery_path': lambda row, _: row['path'],
        'load_jsonl': lambda path: [json.loads(line) for line in path.read_text().splitlines()],
        'json': json, 'os': os,
    })
    ranked = np.array([[0, 1, 2]])
    result = ns['verify_candidates'](cfg, SimpleNamespace(score=score), [query], gallery,
                                     {'self': 0, 'a': 1, 'b': 2}, ranked, ranked, 0)
    assert [p.name for p in calls] == ['a', 'b', 'a', 'b']
    assert result[2] == [True] and result[3] == [True]
    calls.clear()
    ns['verify_candidates'](cfg, SimpleNamespace(score=score), [query], gallery,
                            {'self': 0, 'a': 1, 'b': 2}, ranked, ranked, 0)
    assert calls == []


def test_wiser_cache_namespace_tracks_images_config_and_prepared_models(tmp_path):
    module = runpy.run_path(str(ROOT / 'methods/published/wiser/cache_protocol.py'))
    namespace = module['namespace_caches']
    image = tmp_path / 'image'; image.write_bytes(b'old')
    gallery = tmp_path / 'gallery.jsonl'
    gallery.write_text(json.dumps({'image_id': 'i', 'path': 'image'}) + '\n')
    queries = tmp_path / 'queries.jsonl'; queries.write_text('{}\n')
    marker = tmp_path / 'prepared.json'; marker.write_text('{}')
    cfg = {'data': {'gallery_manifest': str(gallery), 'query_manifest': str(queries)},
           'checkpoint': {'prepared_marker': str(marker)},
           'cache': {'dir': 'runs/wiser/cache', 'verifier_dir': 'runs/wiser/cache/verifier'}}
    first, _ = namespace(cfg, tmp_path)
    image.write_bytes(b'new')
    second, _ = namespace(cfg, tmp_path)
    assert first['cache'] != second['cache']
    marker.write_text('{"model": "new"}')
    third, _ = namespace(cfg, tmp_path)
    assert second['cache'] != third['cache']
    assert cfg['cache']['dir'] == 'runs/wiser/cache'


def test_source_score_reuse_rejects_new_values_with_same_shape(tmp_path):
    path = tmp_path / 'scores.npy'; np.save(path, np.array([[1., 2.]], np.float32))
    run = {'scores_sha256': sha256_file(path)}
    require_score_artifact(run, path)
    np.save(path, np.array([[2., 1.]], np.float32))
    with pytest.raises(RuntimeError, match='Source scores differ'):
        require_score_artifact(run, path)


def test_person_cache_keeps_precision_but_not_matching_or_score_chunks(tmp_path):
    import yaml
    from cpr_person.cache import feature_config_hash
    path = tmp_path / 'config.yaml'
    cfg = {'method': 'person', 'runtime': {'feature_cache_dtype': 'float16', 'score_chunk': 100},
           'setmatch': {'unmatched_score': -1}}
    path.write_text(yaml.safe_dump(cfg)); original = feature_config_hash(path)
    cfg['setmatch']['unmatched_score'] = -.5
    cfg['runtime']['score_chunk'] = 200
    path.write_text(yaml.safe_dump(cfg))
    assert feature_config_hash(path) == original
    cfg['runtime']['feature_cache_dtype'] = 'float32'
    path.write_text(yaml.safe_dump(cfg))
    assert feature_config_hash(path) != original


def test_evaluation_binds_scores_and_rejects_row_order_changes(tmp_path, monkeypatch, write_benchmark_views):
    from PIL import Image
    Image.new('RGB', (2, 2), 'red').save(tmp_path / 'ref.png')
    Image.new('RGB', (2, 2), 'blue').save(tmp_path / 'target.png')
    gallery = [{'image_id': name, 'path': str(tmp_path / (name + '.png')), 'person_ids': ['id']}
               for name in ('ref', 'target')]
    queries = [{'query_id': 'q', 'image_id': 'ref', 'case': 'INDIVIDUAL', 'target_ids': ['id'],
                'full_positive_ids': ['target']}]
    write_benchmark_views(tmp_path, gallery, queries)
    method = 'gme_qwen2_vl_2b'; directory = tmp_path / 'runs' / method; directory.mkdir(parents=True)
    path = directory / 'scores.npy'; np.save(path, np.array([[9., 1.]], np.float32))
    run = {'result_protocol': evaluate.RESULT_PROTOCOL, 'implementation': {'evaluate.py': sha256_file(ROOT/'evaluate.py')}, 'method': method, 'higher_is_better': True, 'data_fingerprint': manifest_fingerprint(tmp_path),
           'image_provenance': {'gallery_image_content_sha256': gallery_image_digest(tmp_path, gallery)},
           'scores_sha256': sha256_file(path), 'gallery_image_ids': ['ref', 'target'], 'query_ids': ['q']}
    atomic_json(directory / 'run.json', run)
    for name, value in {'ROOT': tmp_path, 'RUNS_DIR': tmp_path / 'runs',
                        'OUTPUTS_DIR': tmp_path / 'outputs'}.items():
        monkeypatch.setattr(evaluate, name, value)
    monkeypatch.setattr('sys.argv', ['evaluate.py', '--method', method])
    evaluate.main()
    output = tmp_path / 'outputs' / method
    metrics = json.loads((output / 'metrics.json').read_text())
    evaluated_run = json.loads((output / 'run.json').read_text())
    assert metrics['run_metadata_sha256'] == canonical_hash(evaluated_run)
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    np.save(path, np.array([[1., 9.]], np.float32))
    with pytest.raises(ValueError, match='Score bytes differ'):
        evaluate.main()
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    run['scores_sha256'] = sha256_file(path)
    run['gallery_image_ids'] = ['target', 'ref']
    atomic_json(directory / 'run.json', run)
    with pytest.raises(ValueError, match='ordering'):
        evaluate.main()


@pytest.mark.parametrize('all_methods', [False, True])
def test_checkpoint_unavailable_is_nonzero(monkeypatch, tmp_path, all_methods):
    monkeypatch.setattr('sys.argv', ['run_baseline.py', '--all'] if all_methods
                        else ['run_baseline.py', 'clip_image'])
    monkeypatch.setattr(run_baseline, 'check_table_builder', lambda: None)
    monkeypatch.setattr(run_baseline, 'run_pipeline', lambda *_: False)
    # --all writes batch status and removes blocked dependents' run.json under
    # ROOT; never let a test touch real results in the checkout.
    methods = run_baseline.discover_methods()
    monkeypatch.setattr(run_baseline, 'discover_methods', lambda: methods)
    monkeypatch.setattr(run_baseline, 'ROOT', tmp_path)
    with pytest.raises(SystemExit) as error:
        run_baseline.main()
    assert error.value.code != 0
    if not all_methods:
        assert error.value.code == 42


def test_s11_checkpoint_dependency_resolves_existing_adapter():
    module = runpy.run_path(str(ROOT / 'methods/simple/qwen_vl_rerank/download_checkpoint.py'))
    assert module['S7'].is_file()


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -.01, 1.01, True, '0.5'])
def test_table_rejects_invalid_numeric_metrics(value):
    with pytest.raises(ValueError):
        build_tables.format_metric(value)


def test_ipcir_query_weights_and_scaling_are_independent_of_other_queries_and_self():
    torch = pytest.importorskip("torch")
    score = functions("methods/published/imagine_and_seek/run.py", ["robust_components"],
                      {"torch": torch})["robust_components"]
    rng = np.random.default_rng(10)
    original, target = rng.normal(size=(2, 3, 2, 6)).astype(np.float32)
    source, proxy = rng.normal(size=(2, 2, 6)).astype(np.float32)
    gallery = rng.normal(size=(8, 6)).astype(np.float32)
    refs = np.array([2, 4])
    cfg = {"retrieval": {"negative_topk": 3, "denominator_epsilon": 1e-6,
                         "debiased_temperature": .3, "source_weight": .2,
                         "semantic_weight": .5, "proxy_weight": .8}}
    actual = score(original=original, target=target, gallery=gallery, source=source,
                   proxy_mean=proxy, references=refs, cfg=cfg, device="cpu")
    for i, ref in enumerate(refs):
        eligible = np.delete(gallery, ref, axis=0)
        penalty = np.maximum(original[:, i] @ eligible.T - target[:, i] @ eligible.T, 0)
        neg = np.sort(penalty)[:, -3:].sum(axis=1)
        weights = np.exp(neg / neg.max() / .3)
        weights /= weights.sum()
        direction = (target[:, i] - original[:, i]).mean(axis=0)
        expected = (.2 * proxy[i].max() / source[i].max() * source[i]
                    + .5 * proxy[i].max() / direction.max() * direction + .8 * proxy[i])
        np.testing.assert_allclose(actual[0][i], weights @ target[:, i], atol=1e-6)
        np.testing.assert_allclose(actual[2][i], expected, atol=1e-6)
        np.testing.assert_allclose(actual[3][i], weights, atol=1e-6)
    # An unchanged caption has no semantic direction; it still yields a finite query.
    neutral = score(original=target, target=target, gallery=gallery, source=source,
                    proxy_mean=proxy, references=refs, cfg=cfg, device="cpu")
    assert np.isfinite(neutral[2]).all()
    np.testing.assert_allclose(neutral[3], np.full((2, 3), 1/3))


def test_basic_expands_only_from_eligible_crops_but_scores_the_complete_gallery():
    torch = pytest.importorskip("torch")
    cls = functions("methods/published/basic_setmatch/run.py", ["BasicScorer"],
                    {"torch": torch})["BasicScorer"]
    scorer = object.__new__(cls)
    scorer.device = "cpu"
    scorer.args = SimpleNamespace(standardize_features=False, do_query_expansion=True,
                                  normalize_similarities=False, harris_lambda=.1)
    generator = torch.Generator().manual_seed(3)
    db = torch.nn.functional.normalize(torch.randn(32, 5, generator=generator))
    query, text = db[:1], db[1:2]
    scorer.projection = torch.eye(5)
    scorer.centered_database = db
    scores = scorer.score(query, text, reference_ranges=[(slice(0, 1), 0, 9)])
    scorer.centered_database = db[9:]
    expected = scorer.score(query, text)
    assert scores.shape == (1, 32)
    torch.testing.assert_close(scores[:, 9:], expected)


def test_body_encoder_forwards_original_fractional_boxes_and_worker_crops(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from cpr_person.detection import read_rgb
    from cpr_baselines import scene_worker
    from cpr_baselines.scene_protocol import DIM
    pixels = np.arange(8 * 11 * 3, dtype=np.uint8).reshape(8, 11, 3)
    path = tmp_path / "im.png"
    Image.fromarray(pixels).save(path)
    box = [-1.5, 1.6, 7.4, 8.5]
    seen = []
    def images(crops, batch):
        seen.extend(np.array(c) for c in crops)
        return torch.ones(len(crops), DIM)
    monkeypatch.setattr(scene_worker, "Siglip2Encoder", lambda *a, **kw: SimpleNamespace(images=images))
    def crops(inputs, batch):
        assert inputs[0][0] == path
        np.testing.assert_array_equal(inputs[0][1], box)
        return scene_worker.encode({"kind": "crops", "checkpoint": "fixture", "device": "cpu",
            "inputs": [{"path": str(p), "box": list(b)} for p,b in inputs], "batch_size": batch})
    compute = functions("methods/simple/person_compose_setmatch/run.py", ["compute_person_features"],
        {"DIM": DIM, "image_path": lambda *_: path, "write_json": atomic_json, "sha256_file": sha256_file,
         "meta_path": lambda p: p.with_suffix(".json")})["compute_person_features"]
    values = compute(gallery=[{"path": str(path)}], offsets=np.array([0,1]), boxes=np.array([box]),
        model=SimpleNamespace(crops=crops), preprocess=None, cache_path=tmp_path/"features.npy", cache_meta={},
        batch_size=1, device="cpu", np_dtype=np.float16)
    np.testing.assert_array_equal(seen[0], np.array(read_rgb(path).crop(box)))
    assert values.dtype == np.float16 and values.shape == (1,DIM)
