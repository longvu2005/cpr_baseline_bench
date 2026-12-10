"""Explicit comparison groups; equal shared features do not imply equal models."""
from cpr_person.protocol import PERSON_METHODS, SHARED_ENCODER_METHODS

SHARED_BACKBONE = 'SigLIP2 Base/16-256'
NATIVE_PERSON = {
    'groundingdino_clipreid_set': 'CLIP-ReID ViT-B/16',
    'groundingdino_clipreid_set_text': 'CLIP-ReID ViT-B/16 + SigLIP2 Base',
    'reid_set_qwen_edit_proxy': 'CLIP-ReID ViT-B/16 + SigLIP2 Base',
    'retrieve_qwen25vl_rerank': 'CLIP-ReID + SigLIP2 Base + Qwen2.5-VL',
    'word4per_setmatch': 'Word4Per CLIP ViT-B/16',
    'fafa_setmatch': 'FAFA released BLIP-2',
    'instruct_reid_setmatch': 'Instruct-ReID PASS ViT-B + BERT',
    'basic_setmatch': 'BASIC official OpenCLIP preset',
    'adafocal_setmatch': 'AdaFocal released BLIP-2',
    'structured_caption_retrieval': 'Qwen2.5-VL + sentence encoder',
}
NATIVE_SCENE = {
    'pic2word': 'Pic2Word CLIP ViT-L/14',
    'lincir': 'LinCIR CLIP ViT-L/14',
    'searle_xl': 'SEARLE CLIP ViT-L/14',
    'context_i2w': 'Context-I2W CLIP ViT-L/14',
    'fti4cir': 'FTI4CIR CLIP ViT-L/14',
    'magiclens_large': 'MagicLens CLIP ViT-L/14',
    'imagine_seek': 'LDRE-L CLIP ViT-L/14 + IP-CIR',
    'bge_vl_mllm_s1': 'BGE-VL-MLLM-S1',
    'gme_qwen2_vl_2b': 'GME-Qwen2-VL-2B',
    'wiser': 'WISER official encoders + API refiner',
    'qwen_caption_to_caption': 'Qwen2.5-VL + sentence encoder',
}


def comparison(method):
    person = method in PERSON_METHODS
    shared = method in SHARED_ENCODER_METHODS
    backbone = NATIVE_PERSON.get(method, NATIVE_SCENE.get(method, SHARED_BACKBONE if shared else 'Native checkpoint'))
    views = 'Body crops' if person else 'Whole scene'
    if method in {'groundingdino_clipreid_set_text', 'reid_set_qwen_edit_proxy',
                  'retrieve_qwen25vl_rerank', 'adafocal_setmatch'}:
        views = 'Body crops + whole scene'
    if method == 'qwen_image_edit_clip':
        views = 'Whole scene + generated proxy'
    if method == 'per_person_clip_compose_setmatch':
        cohort = 'Shared SigLIP2 / body'
    elif method in NATIVE_PERSON and shared:
        cohort = 'Native + shared SigLIP2'
    elif shared:
        cohort = 'Shared SigLIP2 / scene'
    else:
        cohort = 'Native pretrained'
    return {
        'schema': 'siglip2-fair-comparison-v1', 'cohort': cohort,
        'retrieval_backbone': backbone, 'image_views': views,
        'selector': SHARED_BACKBONE if person else 'None',
        'detector': 'RCR BPJDet-S v3 body boxes' if person else 'None',
        'uses_head_features': False,
        'alias_of': 'clip_early_fusion' if method == 'siglip2_compose' else None,
    }
