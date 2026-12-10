"""Select one common membership policy on canonical VAL, then freeze it for TEST.

GT head annotations are used only here to evaluate body localization. The
inference selector never reads them, identities, case labels or target counts.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark_data import load_jsonl, split_paths, verify_manifest, manifest_image_digest
from cpr_person.cache import ROOT, StageCache, atomic_json, read_json, sha256_file
from cpr_person.detection import protocol_config, get_detections
from cpr_person.localization import Siglip2Selector, localize_queries

SCHEMA = 'siglip2-val-subject-membership-f1-v1'
THRESHOLDS = [-1.0, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
MARGINS = [0.0, 0.01, 0.03, 0.05, 0.10, 0.20]
RECEIPT = ROOT / 'cpr_person/selector_calibration.json'


def implementation():
    return {name: sha256_file(ROOT / name) for name in (
        'cpr_person/selector_calibration.py', 'cpr_person/localization.py',
        'cpr_baselines/siglip2.py', 'cpr_baselines/scene_protocol.py')}


def body_labels(boxes, fallback, heads):
    """One-to-one geometry match: head containment >= .5, IoU breaks ties."""
    labels = [None] * len(boxes)
    if not len(boxes) or not heads:
        return labels
    bodies = np.asarray(boxes, np.float64)
    gt = np.array([[h['x'], h['y'], h['x']+h['width'], h['y']+h['height']] for h in heads], np.float64)
    intersection = np.maximum(0, np.minimum(bodies[:,None,2:],gt[None,:,2:]) -
                              np.maximum(bodies[:,None,:2],gt[None,:,:2])).prod(-1)
    head_area = (gt[:,2:]-gt[:,:2]).prod(-1)
    body_area = (bodies[:,2:]-bodies[:,:2]).prod(-1)
    containment = intersection / np.maximum(head_area, 1e-12)
    iou = intersection / np.maximum(body_area[:,None]+head_area[None,:]-intersection,1e-12)
    cost = containment + .001 * iou
    cost[np.asarray(fallback,dtype=bool)] = -1
    rows,cols = linear_sum_assignment(-cost)
    for r,c in zip(rows,cols,strict=True):
        if not fallback[r] and containment[r,c] >= .5:
            labels[int(r)] = str(heads[c]['identity_id'])
    return labels


def membership_score(members, queries, labels):
    cases, values = defaultdict(list), []
    for people, query in zip(members,queries,strict=True):
        subjects = []
        for selected, subject in zip(people,query['subjects'],strict=True):
            expected = set(map(str,subject['identity_ids']))
            if not expected:
                raise ValueError('VAL subject is missing identity annotations')
            predicted = {labels[m['global_person_index']] for m in selected
                         if m['global_person_index'] is not None and labels[m['global_person_index']] is not None}
            correct = len(expected & predicted)
            # Every selected component counts, including duplicates/unmatched bodies.
            subjects.append(2 * correct / (len(selected)+len(expected)))
        value = float(np.mean(subjects))
        values.append(value)
        cases[query['case']].append(value)
    per_case = {key:float(np.mean(rows)) for key,rows in cases.items()}
    mean,macro = float(np.mean(values)),float(np.mean(list(per_case.values())))
    return {'objective': (mean+macro)/2, 'query_mean_f1':mean,
            'case_macro_f1':macro, 'case_f1':per_case}


def fit(queries, gallery, detections, cfg, similarities, labels):
    trials = []
    for threshold in THRESHOLDS:
        for margin in MARGINS:
            selector = {**cfg, 'membership_threshold':threshold, 'membership_margin':margin}
            members,stats = localize_queries(queries,gallery,detections,selector,None,
                                             similarity_rows=similarities)
            trials.append({'membership_threshold':threshold, 'membership_margin':margin,
                           'max_members_per_subject':int(cfg['max_members_per_subject']),
                           'extra_member_components':stats['extra_member_components'],
                           **membership_score(members,queries,labels)})
    # Prefer the predeclared policy on an objective tie, then the stricter policy.
    best = max(trials,key=lambda row:(row['objective'],
        -abs(row['membership_threshold']-.2)-abs(row['membership_margin']-.03),
        row['membership_threshold'],-row['membership_margin']))
    return best,trials


def validate_frozen(cfg, val_info=None):
    """Require the selected parameters and exact VAL release, without reading TEST labels."""
    if cfg.get('calibration') == 'fixed_predeclared':
        return None
    if cfg.get('calibration') != 'val_subject_f1_frozen':
        raise ValueError('Unknown shared selector calibration policy')
    record = read_json(RECEIPT)
    if (not record or record.get('schema') != SCHEMA
            or record.get('selection_split') != 'val' or record.get('test_labels_used') is not False
            or record.get('grid') != {'thresholds':THRESHOLDS,'margins':MARGINS}
            or record.get('implementation') != implementation()
            or any(cfg[k] != record['selected'][k] for k in (
                'membership_threshold','membership_margin','max_members_per_subject'))):
        raise RuntimeError('Missing/stale frozen VAL selector calibration; rerun calibration and dependent baselines')
    val_info = val_info or verify_manifest(ROOT,'val')
    if (record['validation_fingerprint'] != val_info['fingerprint']
            or record['validation_sha256'] != val_info.get('rcr_split_sha256')):
        raise RuntimeError('Shared selector was calibrated on a different VAL export')
    return record


def calibrate(annotations, output, device):
    info = verify_manifest(ROOT,'val')
    gm,qm = split_paths(ROOT,'val')
    gallery,queries = load_jsonl(gm),load_jsonl(qm)
    references = {q['image_id'] for q in queries}
    heads = load_jsonl(annotations)
    if any(h['image_id'] not in references for h in heads):
        raise ValueError('Calibration annotations must contain only canonical VAL reference images')
    by_image = defaultdict(list)
    for h in heads:
        by_image[h['image_id']].append(h)
    if references - by_image.keys():
        raise ValueError('Missing head annotations for a VAL reference image')
    for query in queries:
        present = {str(h['identity_id']) for h in by_image[query['image_id']]}
        if any(not set(map(str,s['identity_ids'])) <= present for s in query['subjects']):
            raise ValueError('VAL Subject identities are missing from reference annotations')
    cfg = protocol_config()
    detections = get_detections(gallery,gm,cfg=cfg)
    labels = []
    for i,row in enumerate(gallery):
        a,b = detections.offsets[i:i+2]
        labels.extend(body_labels(detections.boxes[a:b],detections.fallback[a:b],by_image[row['image_id']]))
    from cpr_baselines.scene_encoder import scene_identity
    identity = scene_identity(cfg['selector']['checkpoint'])
    fingerprint = {'validation':info['fingerprint'], 'detections':detections.fingerprint,
                   'shared_encoder':identity, 'implementation':implementation()}
    cache = StageCache('selector_calibration',fingerprint)
    path = cache.find('similarities.json')
    if path:
        similarities = read_json(path)['similarities']
    else:
        # The encoder and localization input allowlist receive no annotations.
        public = [{'image_id':q['image_id'],'subjects':[
            {'select_text':s['select_text']} for s in q['subjects']]} for q in queries]
        similarities = []
        localize_queries(public,gallery,detections,cfg['selector'],Siglip2Selector(cfg['selector'],device),record=similarities)
        cache.write_json('similarities.json',{'similarities':similarities})
    best,trials = fit(queries,gallery,detections,cfg['selector'],similarities,labels)
    if verify_manifest(ROOT,'val') != info:
        raise RuntimeError('VAL manifests changed during selector calibration')
    record = {'schema':SCHEMA, 'selection_split':'val', 'test_labels_used':False,
              'implementation':implementation(), 'shared_encoder':identity,
              'validation_fingerprint':info['fingerprint'],
              'validation_sha256':info['rcr_split_sha256'],
              'validation_image_sha256':manifest_image_digest(ROOT,gm),
              'annotation_sha256':sha256_file(annotations), 'annotation_count':len(heads),
              'detections':detections.fingerprint,
              'objective':'(query-mean subject F1 + equal-case mean subject F1)/2',
              'body_head_matching':'Hungarian head containment + .001 IoU, containment >= .5; fallback unmatched',
              'grid':{'thresholds':THRESHOLDS,'margins':MARGINS},
              'selected':best, 'trials':trials}
    atomic_json(output,record)
    print(best,flush=True)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=RECEIPT)
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    calibrate(args.annotations,args.output,args.device)


if __name__ == '__main__':
    main()
