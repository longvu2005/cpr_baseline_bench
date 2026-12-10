# CPR baseline protocol

The seven new CIR adapters and their native/shared-person choices are
documented in [additional baselines](additional_baselines.md).

The person adapter lives in `cpr_person/`. The official model, checkpoint,
composition function and pairwise score remain in each method directory.
This is a CPR benchmark adaptation, not a claim that the published method used
these detection, localization or image aggregation procedures.

## Coverage

| ID / directory | Representation or scoring retained | Shared detection | Shared localization | Partial SetMatch |
| --- | --- | --- | --- | --- |
| clip_image `clip_image` | Full-image CLIP | No | No | No |
| clip_text `clip_text` | Text to full-image CLIP | No | No | No |
| clip_early_fusion `clip_early_fusion` | Global early fusion | No | No | No |
| clip_late_fusion `clip_late_fusion` | Global late fusion | No | No | No |
| groundingdino_clipreid_set `groundingdino_clipreid_set` | Official MSMT17 CLIP-ReID, cosine | Yes | Yes | Yes |
| groundingdino_clipreid_set_text `groundingdino_clipreid_set_text` | Adapted groundingdino_clipreid_set + global CLIP text, original fusion | Inherited groundingdino_clipreid_set | Inherited groundingdino_clipreid_set | ReID branch |
| qwen25vl_rewrite_clip `qwen25vl_rewrite_clip` | Text rewriting + full-image CLIP | No | No | No |
| qwen_image_edit_clip `qwen_image_edit_clip` | Generated full-scene proxy + CLIP | No | No | No |
| reid_set_qwen_edit_proxy `reid_set_qwen_edit_proxy` | Adapted groundingdino_clipreid_set + original qwen_image_edit_clip proxy/fusion | Inherited groundingdino_clipreid_set | Inherited groundingdino_clipreid_set | ReID branch |
| per_person_clip_compose_setmatch `per_person_clip_compose_setmatch` | Native ViT-L/14 image/text composition, cosine | Yes | Yes, B/32 | Yes |
| retrieve_qwen25vl_rerank `retrieve_qwen25vl_rerank` | Full-scene VLM reranking | groundingdino_clipreid_set_text first stage | groundingdino_clipreid_set_text first stage | First stage only |
| word4per_setmatch `word4per_setmatch` | Official Word4Per Stage-2 pseudo-word composition, cosine | Yes | Yes | Yes |
| fafa_setmatch `fafa_setmatch` | Official multimodal FAFA, native soft-FDA top-k token mean | Yes | Yes | Yes |
| instruct_reid_setmatch `instruct_reid_setmatch` | Official instruction-aware fusion, negative squared Euclidean | Yes | Yes | Yes |
| pic2word `pic2word` | Native full-image composition | No | No | No |
| lincir `lincir` | Native full-image composition | No | No | No |
| magiclens_large `magiclens_large` | Native full-image encoder | No | No | No |
| bge_vl_mllm_s1 `bge_vl_mllm_s1` | Native scene/image retrieval | No | No | No |
| basic_setmatch `basic_setmatch` | Official BASIC scorer and parity check | Yes | Yes | Yes |
| adafocal_setmatch `adafocal_setmatch` | Full-reference context + predicted anchor; native max-token similarity | Yes | Yes | Yes |
| imagine_and_seek `imagine_seek` | Full-scene generation, per-query IP-CIR | No | No | No |
| wiser `wiser` | Native scene retrieval | No | No | No |

## Scene CLIP

clip_image–clip_late_fusion and the benchmark CLIP branches of groundingdino_clipreid_set_text–reid_set_qwen_edit_proxy and retrieve_qwen25vl_rerank use RCR Proposed's
frozen Hugging Face `openai/clip-vit-base-patch32`, revision
`3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Images use stored RGB pixels,
PIL bicubic black letterbox to 224, then HF normalization without resize/crop.
Text uses CLIPTokenizerFast with native EOS, right padding and truncation to 77.
Only native pretrained 512-dimensional globals are used; no learned Proposed
projection is loaded. Features are L2-normalized before retrieval. clip_text–clip_late_fusion and groundingdino_clipreid_set_text encode the finalized instruction.
qwen25vl_rewrite_clip embeds the Qwen rewrite and qwen_image_edit_clip embeds the generated proxy. reid_set_qwen_edit_proxy reuses the
qwen_image_edit_clip scores and retrieve_qwen25vl_rerank reranks the aligned groundingdino_clipreid_set_text shortlist. Published native encoders
and per_person_clip_compose_setmatch's person-crop ViT-L/14 remain method-specific.

With `--rcr-scene-cache` (or `CPR_RCR_SCENE_CACHE`), gallery globals are read
directly from RCR's `cache/scene/index.pt` in split-gallery order; sixteen
label-free images are re-encoded to confirm the pipeline (cosine >= 0.999).
Query texts, rewrites and generated images are always encoded by the same worker.

clip_early_fusion and clip_late_fusion select the RCR fusion weight grid on val by the RCR checkpoint score. clip_late_fusion standardizes
each score branch over the split gallery with the reference image excluded.

## Detection and crop convention

Use the completed `bpjdet-body-head-v3` index produced by current RCR for the
same finalized gallery. If needed, build it once in the RCR Proposed environment.

```bash
.venv-proposed/bin/python tools/run.py build-cache --config configs/proposed.yaml --cache-stage detections
```

- The benchmark validates the content ID of the entire index, finalized gallery
  order and the pinned BPJDet-S implementation, weights and settings.
- The adapter projects only `boxes_pixel` (float32 body `xyxy`) onto the selected
  split and preserves their order. PIL crops use the original coordinates,
  including out-of-frame padding. Head boxes and the head mask are checked for
  index integrity. RCR already used its head associations to resolve duplicate
  body slots when constructing the index.
- As in RCR FAFA, accepted boxes carry an eligibility marker of `1.0`. Images
  without boxes get one flagged full-image fallback. Query localization adds
  full-image slots only when there are too few candidates for the Subject slots.
- The benchmark reads the original RCR index and reuses its boxes across person
  methods. As in RCR, an index without image digests is bound by its content ID,
  gallery order and per-image sizes; current image bytes enter every run fingerprint.
  See the [Kaggle parity checks](kaggle.md#direct-parity-tests) for verification.
- Rebuild person localization and feature caches and rerun dependent methods
  after switching indexes. Earlier DINO and BPJDet v2 indexes fail validation.
  The historical `groundingdino_clipreid_set*` IDs remain valid CLI names.

## Subject localization and GROUP

Only `image_id` and `subjects[].select_text` enter localization. The same
OpenAI CLIP ViT-B/32 checkpoint and tokenizer pins encode predicted crops and
selection descriptions. No case, identity labels, annotation boxes, positive
sets or target image IDs infer membership.

If a reference has fewer candidates than Subject slots, add exactly that many
flagged full-reference candidates. Maximum-sum Hungarian assignment gives
every Subject a distinct anchor, including a fallback anchor when needed.
Unused real people may join a Subject when both conditions hold:

\[
S_{s,p} \ge 0.20,\qquad S_{s,p} \ge S_{s,a_s}-0.03.
\]

Each Subject has at most `5` members, including its anchor. Consider extras
in stable descending similarity order; competing Subjects use highest
similarity, then Subject order. A predicted person belongs to at most one
Subject. Fallbacks do not become extra members.

The cap and thresholds are RCR FAFA's fixed values and are kept for parity. In
val, one of 1,799 queries has a Subject with more than five annotated identities
(six, GROUP); test has one as well, which is not used for any decision. A
different cap would have to be chosen on val from the recorded
`predicted_member_count_histogram` and then applied to every person method.

INDIVIDUAL, GROUP, DUAL and RELATIONAL use this same rule. A single Subject
can yield several components. Each native person encoder processes every
member with that Subject's native modification/instruction text. AdaFocal keeps
the complete reference image and applies its official anchor transform/mask
for each selected member. Its existing explicit handling of an anchor removed
by native TargetPad remains recorded in `invalid_localization_queries`.

**FAFA text routing versus other person baselines.** `fafa_setmatch` uses
RCR Proposed's complete `final_change` reanchored to each Subject using the
exact `subject_conditions()` logic from `src/rcr/proposed/cache/native.py`.
The imported per-Subject `modify_text` (independently split clauses) is ignored
by FAFA only. `select_text` continues to select reference crops by CLIP.
No other method's instruction text or the shared imported manifest is changed.
This aligns the native FAFA image-text inputs, not Proposed's learned matching,
so do not expect equivalent end-to-end rankings.

**groundingdino_clipreid_set now uses text for localization.** Its public ID is unchanged; display name
and metadata explicitly identify the adaptation. Text does not enter its ReID
encoder or cosine pair score. The separately labeled diagnostic is:

```bash
python methods/simple/reid_set/run.py --text-free-diagnostic
```

That diagnostic uses all reference detections, skips the selector, writes to
`runs/groundingdino_clipreid_set_textfree_diagnostic/`, and is not included in
the shared-person comparison table.

## Partial SetMatch and unmatched references

For the native pair-score matrix \(S\in\mathbb R^{K\times N}\), match exactly
\(m=\min(K,N)\) real one-to-one pairs to maximize their sum:

\[
\operatorname{Score}(S)=\frac{\sum_{(i,j)\in M^*}S_{i,j}+(K-m)b}{K}.
\]

This is a mean over all query components. It gives partial credit for `K>N`,
returns `b` when `N=0`, and forces the `m` real pairs even if a real score is
below `b`. A gallery person cannot be reused. Non-finite inputs fail explicitly.
Vectorized `K=1`, `K=2` and `N=1/2` specializations are exact; larger problems
use rectangular Hungarian. Native pair scores are never replaced by FAFA's.

| Methods | Fixed unmatched reference | Source |
| --- | --- | --- |
| Word4Per, FAFA, CLIP-ReID, per_person_clip_compose_setmatch, AdaFocal | `-1.0` | Lower bound of normalized cosine, top-k mean cosine or max-token cosine |
| groundingdino_clipreid_set_text, reid_set_qwen_edit_proxy | groundingdino_clipreid_set's `-1.0` before fusion | Same ReID branch; global/proxy fusion remains native |
| BASIC | Computed once from official external resources | Analytic lower bound of its unchanged polynomial score |
| Instruct-ReID | Selected on full val | 21 native-distance quantiles; val checkpoint score; smallest-score tie break |

BASIC bounds centered unit-vector norms using its official means, then bounds
the normalized nonnegative image/text scores. The score polynomial is separately
concave, so its minimum over that fixed rectangle occurs at a corner. No CPR
evaluation statistics or labels choose this value. The resolved numeric value
and source are recorded in `run.json`.

Instruct-ReID's native fusion vectors are **not L2-normalized**, so there is no
universal cosine bound. Its default now computes a deterministic grid of 21
quantiles from at most 200,000 evenly spaced val query/gallery component pairs,
without normalization. It selects by complete-val checkpoint score, records every trial,
and freezes the result before scoring test. Native real-pair scores and mandatory
rectangular matching are unchanged. The expensive native distances/matching are
reused across penalty candidates. This run is labeled `Val only`.

An independently frozen external calibration remains an alternative. Select
this protocol before examining test; do not choose between protocols by test:

```bash
python -m cpr_person.calibration \
  --scores /absolute/external_negative_person_pair_scores.npy \
  --queries /absolute/external_queries.jsonl \
  --gallery /absolute/external_gallery.jsonl \
  --checkpoint checkpoints/instruct_reid/inference_language_reid.pth.tar \
  --source-commit 8250f44a301a50d8afcd2e09a46c3e96bf52090d \
  --dataset-id independent_calibration_dataset \
  --noncorresponding-pairs --quantile 0.01 \
  --output checkpoints/instruct_reid/unmatched_calibration.json
```

Use native negative-squared-distance scores of externally verified
noncorresponding pairs. Set `setmatch.unmatched_calibration` in instruct_reid_setmatch config to
that JSON path. Model/checkpoint identity and overlap guards are checked at
load time. Never generate this reference from CPR evaluation pairs or tune its
quantile on evaluation results. Calibration provenance is recorded in the run.

## Shared caches

```text
cache/shared/
  detections/<full-fingerprint>/persons.npz
  query_localization/<full-fingerprint>/members.json
```

Both files have content-checksummed `.meta.json` sidecars. Fingerprints include
ordered manifest hashes, actual gallery image byte hashes, the RCR detection
cache ID and file SHA256, adapter version, selector checkpoint checksum and
membership parameters. Localization also records the projected box array digest.
Atomic writes and OS locks protect both caches.

Projection and image hashing run on CPU using the supplied index. A matching
localization cache skips CLIP Subject selection. Native feature caches
also include their shared detection identity, native checkpoint and relevant
preprocessing configuration. Ordinary SetMatch parameters and score chunk sizes are excluded from native
embedding configuration keys. Changes to shared implementation files
conservatively invalidate dependent stages. FAFA retains separate
gallery/query feature and component-score stages for CPU-only reaggregation.

For Kaggle, use a writable root and separate read roots (colon separated on
Linux/macOS; OS path separator on Windows):

```bash
export CPR_RCR_DETECTION_CACHE=/kaggle/input/rcr-cache/cache/detections
export CPR_SHARED_CACHE_ROOT=/kaggle/working/cpr_shared
export CPR_SHARED_CACHE_READ_ROOTS=/kaggle/input/cpr-shared-person-cache/cache/shared
# Optional mounted CLIP selector weights, always checksummed:
export CPR_CLIP_SELECTOR_CHECKPOINT=/absolute/ViT-B-32.pt
```

`CPR_REQUIRE_SHARED_CACHE=1` refuses a missing detection or localization cache.
groundingdino_clipreid_set additionally retains `--preflight-only` and `--require-detection-cache`.

Inspect actual mounted datasets before selecting paths:

```bash
python -m cpr_person.cache_tools inspect /kaggle/input/fafa-data /kaggle/input/rcr-proposed-cache
python -m cpr_person.cache_tools import-shared /absolute/verified_shared_root \
  --gallery-manifest data/test/gallery.jsonl --query-manifest data/test/queries.jsonl
```

Use the actual mount paths in the notebook if they differ. Import performs no
model inference and fails closed unless full fingerprints, content checksums
and semantic arrays/memberships match. Legacy files without equivalent
provenance are reported for inspection, not accepted by tensor shape.

## Install, validate and run

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
python -m compileall -q cpr_person methods scripts tests run_baseline.py build_tables.py
python run_baseline.py --list
python validate_data.py
export CPR_RCR_DETECTION_CACHE=/path/to/rcr/cache/detections
python run_baseline.py fafa_setmatch
# Or any stable method ID / directory alias:
python run_baseline.py word4per_setmatch
python run_baseline.py groundingdino_clipreid_set
```

The runner requires a completed RCR index for registered person methods and
prepares the shared CLIP and native method environments separately. It
runs inference on the imported test split, evaluates it and builds tables. Word4Per still needs the independently
reproduced Stage-2 artifacts described in
`checkpoints/word4per/README.word4per.md`.

reid_set_qwen_edit_proxy requires completed groundingdino_clipreid_set and qwen_image_edit_clip source runs on exactly the same manifests:

```bash
python run_baseline.py groundingdino_clipreid_set
python run_baseline.py qwen_image_edit_clip
python run_baseline.py reid_set_qwen_edit_proxy
```

groundingdino_clipreid_set_text and per_person_clip_compose_setmatch default to alpha selection on RCR val. reid_set_qwen_edit_proxy selects alpha on the
same val split. retrieve_qwen25vl_rerank uses groundingdino_clipreid_set_text's validation-selected alpha and branch scores to
select its rerank settings. The selectors require the val manifests from the
same finalized RCR import as the test manifests.

To attempt every configured baseline in dependency order:

```bash
python run_baseline.py --all --rcr-detection-cache /path/to/rcr/cache/detections
```

Prepare the required checkpoints and both RCR splits first. Failures are reported and remaining methods are attempted; the command
returns nonzero if any method fails. Checkpoint-unavailable methods keep the
existing explicit unavailable status and produce no substitute scores.

Optional native CUDA smoke test after installing the selected method's
requirements and preparing its checkpoints:

```bash
python scripts/smoke_person_runtime.py --methods fafa_setmatch
python scripts/smoke_person_runtime.py --methods word4per_setmatch basic_setmatch adafocal_setmatch
```

Instruct-ReID's default performs complete-val penalty selection. Use its full
runner for that protocol; a smoke invocation requires a separately frozen external
calibration and refuses to start automatic validation tuning. Smoke is not a way
to select between these protocols.

Smoke uses a temporary 40-scene/4-query subset and checks finite output shape;
it never evaluates or reports those subset scores as benchmark results.
reid_set_qwen_edit_proxy/retrieve_qwen25vl_rerank are tested through their inherited branches in CPU integration tests;
their full native proxy/verifier runs still need their configured source runs.

Every normal run preserves complete gallery/query ordering and the
`scores.npy` / `run.json` contract, including the reference image column.
The evaluator excludes the reference from metrics. Reranking also excludes it from the candidate shortlist. Tables skip old person-protocol
results and reject different actual detection/membership digests; rerun all
affected methods before comparing this protocol with itself.
