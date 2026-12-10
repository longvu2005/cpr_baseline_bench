"""Shared backbone, long-text, crop and validation-only fusion regressions."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from cpr_baselines.scene_protocol import MODEL, REVISION, DIM, SPEC, check_config
from cpr_baselines.siglip2 import LetterboxProcessor, encode_native_text
from cpr_person.protocol import PERSON_METHODS

ROOT = Path(__file__).resolve().parents[1]


def test_all_replaceable_backbones_and_selectors_use_one_pinned_protocol():
    paths = list((ROOT / 'methods').glob('*/*/config.yaml'))
    for path in paths:
        cfg = yaml.safe_load(path.read_text())
        for key in ('model', 'retriever', 'encoder', 'clip_text'):
            value = cfg.get(key, {})
            if value.get('name', '').startswith(('openai/', 'google/siglip')):
                assert value['name'] == MODEL and value['revision'] == REVISION, path
                check_config(value)
        if cfg['method'] in PERSON_METHODS:
            assert cfg['person_protocol'] == 'cpr_person/protocol.yaml'
            if 'query_selector' in cfg.get('localization', {}):
                assert cfg['localization']['query_selector'] == {'protocol': cfg['person_protocol']}
    cfg = yaml.safe_load((ROOT / 'cpr_person/protocol.yaml').read_text())
    assert cfg['selector']['model'] == MODEL and cfg['selector']['revision'] == REVISION
    assert cfg['selector']['calibration'] == 'val_subject_f1_frozen'
    with pytest.raises(ValueError, match='pinned'):
        check_config({'name': 'google/siglip2-so400m-patch14-384', 'revision': REVISION})


def test_native_text_keeps_tail_eos_padding_weighting_and_empty_rows():
    torch = pytest.importorskip('torch')
    calls, blocks = [], []
    def tokenize(texts, **kwargs):
        calls.append((texts, kwargs))
        return {'input_ids': [[int(x) for x in t.split()] for t in texts]}
    def forward(*, input_ids):
        blocks.extend(input_ids.tolist())
        pooled = torch.zeros(len(input_ids), DIM)
        pooled[:, 0] = input_ids.float().sum(1)
        pooled[:, 1] = 1
        return SimpleNamespace(pooler_output=pooled)
    long = ' '.join(['2'] * 63 + ['7'] * 2)
    got = encode_native_text(['', long, '3', ' '], 'cpu', batch_size=2,
                             modules=(tokenize, forward))
    expected = np.zeros((4, DIM), np.float32)
    expected[1, :2] = [127 * 64 + 15 * 3, 67]
    expected[2, :2] = [8, 2]
    expected[3, :2] = [1, 1]
    expected /= np.maximum(np.linalg.norm(expected, axis=1, keepdims=True), 1e-12)
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-6, atol=1e-7)
    assert blocks[0] == [2] * 63 + [1]
    assert blocks[1] == [7, 7, 1] + [0] * 61
    assert calls[0][1] == dict(add_special_tokens=False, truncation=False, verbose=False)
    assert not calls[0][0][0] == ''


@pytest.mark.parametrize('size', [(29, 173), (173, 29), (99, 99), (1, 500)])
def test_letterbox_preserves_geometry_and_requests_native_normalization(size):
    seen = {}
    def processor(**kwargs):
        seen.update(kwargs)
        return kwargs
    image = Image.new('RGB', size, 'white')
    LetterboxProcessor(processor)(image)
    canvas = seen['images'][0]
    assert canvas.size == (256, 256)
    assert seen['do_resize'] is False and seen['return_tensors'] == 'pt'
    box = canvas.getbbox()
    w, h = size
    rw, rh = ((256, max(1, round(h/w*256))) if w > h
              else (max(1, round(w/h*256)), 256))
    left, top = round((256-rw)*.5), round((256-rh)*.5)
    assert box == (left, top, left+rw, top+rh)


def test_compose_alias_uses_exact_same_global_early_fusion_config():
    def config(name):
        c = yaml.safe_load((ROOT / 'methods/simple' / name / 'config.yaml').read_text())
        return {k: v for k,v in c.items() if k not in {'method','output'}}
    assert config('siglip2_compose') == config('clip_early_fusion')


def test_global_fusion_tunes_only_on_val_and_reuses_receipt(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from cpr_baselines import fusion
    val = tmp_path / 'data/val'
    val.mkdir(parents=True)
    gallery = [{'image_id': i} for i in ('ref', 'negative', 'positive')]
    queries = [{'query_id': 'q', 'image_id': 'ref', 'text': 'red shirt',
                'full_positive_ids': ['positive'], 'case': 'INDIVIDUAL'}]
    for name, rows in [('gallery', gallery), ('queries', queries)]:
        (val / f'{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    def verify(root, split):
        assert root == tmp_path and split == 'val'
        return {'fingerprint': {'val': 'only'}}
    monkeypatch.setattr(fusion, 'verify_manifest', verify)
    monkeypatch.setattr(fusion, 'gallery_fingerprint', lambda *a: {'encoder': SPEC})
    calls = []
    def encode(*args):
        calls.append(1)
        return np.array([[1,0],[1,0],[0,1]], np.float32), np.array([[0,1]], np.float32)
    cfg = {'method': 'siglip2_compose', 'model': {'checkpoint': 'unused', 'name': MODEL},
           'tuning': {'image_weights': [i/20 for i in range(21)]},
           'runtime': {'score_batch_size': 2}}
    first = fusion.tune_fusion(tmp_path, cfg, tmp_path/'runs', torch.device('cpu'), encode)
    assert first['split'] == 'val' and first['validation_full_map'] == 1
    assert len(first['trials']) == 21 and first['image_weight'] < .5
    assert fusion.tune_fusion(tmp_path, cfg, tmp_path/'runs', torch.device('cpu'), encode) == first
    assert calls == [1]


def test_calibration_matches_heads_to_bodies_without_labelling_fallbacks():
    from cpr_person.selector_calibration import body_labels
    boxes = [[0,0,20,60],[20,0,40,60],[0,0,40,60]]
    heads = [dict(x=4,y=2,width=8,height=8,identity_id='a'),
             dict(x=24,y=2,width=8,height=8,identity_id='b')]
    assert body_labels(boxes,[False,False,True],heads) == ['a','b',None]
    assert body_labels([[0,20,20,60]],[False],heads[:1]) == [None]


def test_shared_selector_calibration_penalizes_unknowns_and_duplicate_members():
    from cpr_person.selector_calibration import membership_score
    queries=[{'case':'GROUP','subjects':[{'identity_ids':['a','b']}]}]
    member=lambda ref:{'global_person_index':ref}
    perfect=membership_score([[[member(0),member(1)]]],queries,['a','b',None,'a'])
    missing=membership_score([[[member(0)]]],queries,['a','b',None,'a'])
    extra=membership_score([[[member(0),member(1),member(2),member(3)]]],queries,['a','b',None,'a'])
    assert perfect['objective'] == 1
    assert missing['objective'] == pytest.approx(2/3)
    assert extra['objective'] == pytest.approx(2/3)


def test_selector_sweep_reuses_public_similarities_and_cannot_see_test_labels(toy_protocol):
    from cpr_person.adapter import load_person_context
    from cpr_person.selector_calibration import fit
    from cpr_person.localization import localize_queries
    cfg,gallery,queries,gm,qm,_,selector=toy_protocol
    person=load_person_context(gallery,queries,gm,qm,'cpu')
    queries=[{**q,'subjects':[{**s,'identity_ids':[str(i)]} for i,s in enumerate(q['subjects'])],
              'case':['GROUP','DUAL','RELATIONAL'][qi]} for qi,q in enumerate(queries)]
    recorded=[]
    localize_queries(queries,gallery,person.detections,cfg['selector'],selector,record=recorded)
    images,texts=selector.image_calls,selector.text_calls
    best,trials=fit(queries,gallery,person.detections,cfg['selector'],recorded,['0','1',None])
    assert len(trials) == 54 and 0 <= best['objective'] <= 1
    assert (images,texts) == (selector.image_calls,selector.text_calls)


@pytest.mark.parametrize('linked_runs',[False,True])
@pytest.mark.parametrize('method',['clip_image','clip_text','clip_early_fusion','clip_late_fusion','siglip2_compose'])
def test_each_global_entrypoint_scores_complete_gallery_and_records_shared_identity(
        method,linked_runs,tmp_path,monkeypatch,write_benchmark_views):
    pytest.importorskip('torch')
    from cpr_baselines import global_retrieval, fusion
    from benchmark_data import manifest_image_digest
    gallery=[]
    for i in range(3):
        path=tmp_path/f'{i}.png';Image.new('RGB',(3,3),(i*60,0,0)).save(path)
        gallery.append({'image_id':str(i),'path':str(path),'person_ids':['person']})
    queries=[{'query_id':'q','image_id':'0','text':'new clothes','subjects':[],
              'case':'INDIVIDUAL','full_positive_ids':['1'],'target_ids':['person']}]
    write_benchmark_views(tmp_path,gallery,queries,val_gallery=gallery,val_queries=queries)
    cfg=yaml.safe_load((ROOT/'methods/simple'/method/'config.yaml').read_text())
    cfg['runtime']['device']='cpu'
    if linked_runs:
        target=tmp_path/'mounted-runs';target.mkdir()
        (tmp_path/'runs').symlink_to(target,target_is_directory=True)
    class Encoder:
        identity={'protocol':SPEC,'assets_sha256':'a'*64,'implementation_sha256':'b'*64,
                  'runtime':{'environment_sha256':'c'*64}}
        sources={}
    features=np.zeros((3,DIM),np.float32)
    features[0,0]=1;features[1,:2]=[.6,.8];features[2,2]=1
    texts=np.zeros((1,DIM),np.float32);texts[0,1]=1
    monkeypatch.setattr(global_retrieval,'ROOT',tmp_path)
    monkeypatch.setattr(global_retrieval,'resolve',lambda p:(tmp_path/p).resolve())
    monkeypatch.setattr(global_retrieval,'load_scene_encoder',lambda *_:(Encoder(),None))
    fp=lambda ckpt,manifest,name:{'gallery_image_content_sha256':manifest_image_digest(tmp_path,manifest)}
    monkeypatch.setattr(global_retrieval,'gallery_fingerprint',fp)
    monkeypatch.setattr(fusion,'gallery_fingerprint',fp)
    monkeypatch.setattr(global_retrieval,'gallery_features',lambda *a:(features,None,False))
    monkeypatch.setattr(global_retrieval,'text_features',lambda *a:texts)
    global_retrieval.run(cfg)
    output=tmp_path/'runs'/method
    scores=np.load(output/'scores.npy')
    record=json.loads((output/'run.json').read_text())
    assert scores.shape == (1,3) and np.isfinite(scores).all()
    assert record['shared_encoder']['protocol'] == SPEC
    assert record['display_name'].startswith('SigLIP2 Base/16-256')
    assert record['query_ids'] == ['q'] and record['gallery_image_ids'] == ['0','1','2']
    if 'fusion' in method or method == 'siglip2_compose':
        assert record['selection']['split'] == 'val' and len(record['selection']['trials']) == 21


def test_frozen_selector_rejects_changed_val_release_and_changed_policy(tmp_path,monkeypatch):
    from cpr_person import selector_calibration as cal
    receipt=tmp_path/'calibration.json'
    monkeypatch.setattr(cal,'RECEIPT',receipt)
    selected=dict(membership_threshold=.1,membership_margin=.03,max_members_per_subject=5)
    record=dict(schema=cal.SCHEMA,selection_split='val',test_labels_used=False,
                grid={'thresholds':cal.THRESHOLDS,'margins':cal.MARGINS},
                implementation=cal.implementation(),selected=selected,
                validation_fingerprint={'val':'locked'},validation_sha256='split')
    receipt.write_text(json.dumps(record))
    cfg={**selected,'calibration':'val_subject_f1_frozen'}
    info={'fingerprint':{'val':'locked'},'rcr_split_sha256':'split'}
    assert cal.validate_frozen(cfg,info) == record
    with pytest.raises(RuntimeError,match='different VAL'):
        cal.validate_frozen(cfg,{**info,'rcr_split_sha256':'different'})
    with pytest.raises(RuntimeError,match='stale'):
        cal.validate_frozen({**cfg,'membership_margin':.2},info)
    record['test_labels_used']=True;receipt.write_text(json.dumps(record))
    with pytest.raises(RuntimeError,match='stale'):
        cal.validate_frozen(cfg,info)
