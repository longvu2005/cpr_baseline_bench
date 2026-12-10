"""Opt-in real SigLIP 2 forwards compared directly with current RCR Proposed."""
import gc
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
RCR = Path(os.environ.get('CPR_TEST_RCR_REPO', '/nonexistent'))
HF = Path(os.environ.get('CPR_TEST_SIGLIP2', str(ROOT/'checkpoints/siglip2/base-patch16-256')))
pytestmark = pytest.mark.skipif(os.environ.get('CPR_TEST_PRETRAINED_SIGLIP2') != '1',
                               reason='Opt in to real pretrained SigLIP 2 parity')


@pytest.fixture(autouse=True)
def actual_models(monkeypatch):
    if not (RCR/'src/rcr').is_dir() or not (HF/'prepared.json').is_file():
        pytest.fail('Real SigLIP 2 parity requires pinned weights and current RCR checkout')
    monkeypatch.syspath_prepend(str(RCR/'src'))
    monkeypatch.setenv('CPR_SHARED_ENCODER_PYTHON', str(Path(os.sys.executable).absolute()))
    monkeypatch.setenv('CPR_SHARED_ENCODER_CHECKPOINT', str(HF))
    monkeypatch.setenv('USE_TF', '0')
    monkeypatch.setenv('USE_FLAX', '0')
    import torch
    torch.set_num_threads(2)
    yield
    gc.collect()


def pictures(tmp_path):
    rng = np.random.default_rng(52)
    paths = []
    for i, shape in enumerate(((37,139,3), (121,41,3), (67,67,3))):
        path = tmp_path/f'fixture-{i}.png'
        Image.fromarray(rng.integers(0,256,shape,dtype=np.uint8)).save(path)
        paths.append(path)
    return paths


def test_image_pixels_pooled_globals_and_original_rcr_cache(tmp_path, monkeypatch):
    import torch
    from transformers import AutoImageProcessor, SiglipVisionModel
    from rcr.proposed.cache.scene import _LetterboxProcessor, build_cache
    from rcr.proposed.nn.encoders import ImageEncoder
    from cpr_baselines.siglip2 import LetterboxProcessor
    from cpr_baselines.scene_worker import encode
    from cpr_baselines.scene_cache import read_scene_globals
    from cpr_baselines.scene_protocol import MODEL, REVISION
    from cpr_baselines.scene_encoder import normalize, load_scene_encoder, gallery_features, gallery_fingerprint
    from cpr_person.cache import canonical_hash
    import json

    paths = pictures(tmp_path)
    images = [Image.open(p).convert('RGB') for p in paths]
    processor = AutoImageProcessor.from_pretrained(str(HF), local_files_only=True, use_fast=False)
    expected_processor = _LetterboxProcessor(processor, [256,256])
    actual_processor = LetterboxProcessor(processor)
    torch.testing.assert_close(expected_processor(images=images,return_tensors='pt')['pixel_values'],
                               actual_processor(images)['pixel_values'], rtol=0,atol=0)
    model = SiglipVisionModel.from_pretrained(str(HF),local_files_only=True).float().eval()
    native = ImageEncoder(model).eval()
    with torch.inference_mode():
        expected = native(expected_processor(images=images, return_tensors='pt')['pixel_values'])[1].numpy()
    request = {'kind':'images','checkpoint':str(HF),'device':'cpu',
               'inputs':[str(p) for p in paths], 'batch_size':2}
    got = encode(request,image_model=model,processor=actual_processor)
    np.testing.assert_allclose(got, normalize(expected), rtol=1e-5,atol=1e-5)
    ids = ['im0','im1','im2']
    detection = SimpleNamespace(cache_id='fixture',mask=torch.zeros(3,1,dtype=torch.bool),
        validate_gallery=lambda values: None,
        load_geometry=lambda i: {'image_size':images[i].size})
    cache = tmp_path/'native-scene'
    build_cache(ids, paths, cache, native, expected_processor, 'cpu', 'float16',
                {'image_encoder':{'model':MODEL,'revision':REVISION,'scene_size':[256,256]}},
                detections=detection, roi=[])
    rows = [{'image_id':ids[i], 'path':str(paths[i])} for i in (2,0)]
    copied, proof = read_scene_globals(cache/'index.pt',rows,canonical_hash(ids))
    np.testing.assert_allclose(copied,expected[[2,0]],rtol=1e-5,atol=1e-5)
    assert proof['native_global_features_only'] and proof['image_binding'] == 'rcr_gallery_order'
    del model,native
    gc.collect()
    monkeypatch.setattr('cpr_baselines.scene_encoder.read_json',
                        lambda p:{'rcr_gallery_ids_sha256':canonical_hash(ids)})
    monkeypatch.setenv('CPR_RCR_SCENE_CACHE',str(cache))
    monkeypatch.setenv('CPR_SCENE_CACHE_ROOT',str(tmp_path/'shared'))
    gm=tmp_path/'gallery.jsonl';gm.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    scene,_=load_scene_encoder(HF,'cpu');fp=gallery_fingerprint(HF,gm,MODEL)
    a,_,hit=gallery_features(scene,None,rows,None,{'batch_size':2},'cpu',fp)
    b,_,warm=gallery_features(scene,None,rows,None,{'batch_size':2},'cpu',fp)
    assert not hit and warm
    np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(a,normalize(expected[[2,0]]),rtol=1e-5,atol=1e-5)


def test_text_full_instruction_matches_rcr_native_pooling(tmp_path):
    import torch
    from transformers import AutoTokenizer, SiglipTextModel
    from rcr.proposed.nn.encoders import encode_native_text, NATIVE_TEXT_POLICY
    from cpr_baselines.scene_worker import encode
    from cpr_baselines.scene_encoder import load_scene_encoder
    from cpr_baselines.scene_protocol import TEXT_POLICY
    texts=['Subject 1 wears a red jacket.','café Tiếng Việt '+ 'walking '*130, '', ' ']
    tokenizer=AutoTokenizer.from_pretrained(str(HF),local_files_only=True,use_fast=True)
    model=SiglipTextModel.from_pretrained(str(HF),local_files_only=True).float().eval()
    assert NATIVE_TEXT_POLICY == TEXT_POLICY
    with torch.inference_mode():
        expected=encode_native_text(texts,'cpu',batch_size=2,modules=(tokenizer,model)).numpy()
    got=encode({'kind':'texts','checkpoint':str(HF),'device':'cpu','inputs':texts,'batch_size':2},
               text_model=model,tokenizer=tokenizer)
    np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-6)
    assert np.count_nonzero(got[2]) == 0
    del model
    gc.collect()
    scene,_=load_scene_encoder(HF,'cpu')
    np.testing.assert_allclose(scene.texts(texts,2),expected,rtol=1e-6,atol=1e-6)


def test_selector_and_crop_worker_use_identical_original_body_pixels(tmp_path):
    from cpr_person.localization import Siglip2Selector
    from cpr_person.detection import crop_person
    from cpr_baselines.scene_encoder import load_scene_encoder
    paths=pictures(tmp_path)
    boxes=[(-3.5,.5,140.5,38.5),(0,0,41.25,36.75)]
    crops=[crop_person(Image.open(paths[0]).convert('RGB'), b) for b in boxes]
    selector=Siglip2Selector({'checkpoint':str(HF)},'cpu')
    expected=selector.images(crops).numpy()
    del selector
    gc.collect()
    scene,_=load_scene_encoder(HF,'cpu')
    actual=scene.crops([(paths[0],b) for b in boxes],2)
    np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-6)


def test_actual_selector_worker_cold_and_warm_cache(tmp_path,monkeypatch,rcr_detection_index):
    import json
    from cpr_person.cache import canonical_hash,sha256_file
    from cpr_person.detection import get_detections,protocol_config
    from cpr_person.localization import Siglip2Selector,localize_queries,get_localization
    paths=pictures(tmp_path)
    gallery=[{'image_id':str(i),'path':str(p)} for i,p in enumerate(paths[:2])]
    subjects=[{'subject_id':1,'select_text':'a person in a red shirt','identity_ids':['forbidden']}]
    queries=[{'query_id':'group','image_id':'0','subjects':subjects,'case':'GROUP','target_ids':['forbidden']},
             {'query_id':'dual','image_id':'1','subjects':subjects+[{'subject_id':2,'select_text':'person on the right'}]}]
    gm,qm=tmp_path/'gallery.jsonl',tmp_path/'queries.jsonl'
    for manifest,rows in [(gm,gallery),(qm,queries)]:manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    rcr_detection_index(['0','1'],[[-2.5,.5,68.5,37.5],[70.5,0,140.5,38.5]],[0,2,2],
                        sizes=[Image.open(p).size for p in paths[:2]],hashes=[sha256_file(p) for p in paths[:2]])
    monkeypatch.setenv('CPR_SHARED_CACHE_ROOT',str(tmp_path/'shared'))
    detections=get_detections(gallery,gm);cfg=protocol_config()['selector']
    selector=Siglip2Selector(cfg,'cpu')
    expected,stats=localize_queries(queries,gallery,detections,cfg,selector)
    del selector
    gc.collect()
    actual=get_localization(queries,qm,gallery,detections,'cpu')
    assert actual.members == expected
    for key, value in stats.items():
        if isinstance(value, float):
            assert actual.stats[key] == pytest.approx(value, abs=1e-6)
        else:
            assert canonical_hash(actual.stats[key]) == canonical_hash(value)
    assert not actual.cache_hit
    warm=get_localization(queries,qm,gallery,detections,'cpu')
    assert warm.cache_hit and canonical_hash(warm.members) == canonical_hash(expected)
