# CPR Baseline Benchmark

A common RCR evaluation pipeline for 29 retrieval baselines. Native scene
methods and person methods adapted with shared RCR boxes are labeled separately.
Published method names refer to the documented CPR adaptations, not a rerun of
the original paper's dataset or scores.

## Prepare data

Use the same completed RCR final export and image files for every method.

```bash
python prepare_data.py --rcr-final-dir /path/to/rcr/dataset/data/final
python link_gallery.py --source /path/to/rcr/dataset/data/raw/images
python validate_data.py
```

Validation selects parameters. Test is used for final reporting. The importer
preserves canonical RCR ordering and projects reviewed positives onto each
split. See [data fields and layout](data/README.md).

## Run

```bash
python run_baseline.py --list
python run_baseline.py clip_image
python run_baseline.py fafa_setmatch --rcr-detection-cache /path/to/rcr/cache/detections
```

The runner validates data, prepares an isolated method environment, prepares
checkpoints, performs validation selection where configured, scores test,
evaluates and rebuilds tables. Keep each method's requirements separate from
the notebook's global environment. See [method protocols and dependencies](docs/baselines.md)
and [additional scene/caption methods](docs/additional_baselines.md).

Person methods consume the body boxes from RCR's completed BPJDet-S
`bpjdet-body-head-v3` index. Set its path with `--rcr-detection-cache` or
`CPR_RCR_DETECTION_CACHE`. The original index is read directly. Person methods
share the CLIP Subject selector and Partial SetMatch. For the archived RCR
CLIP-based protocol, pass its `cache/scene` with `--rcr-scene-cache` to reuse
compatible native CLIP gallery globals.
Scene methods use their native encoders; clip_image–clip_late_fusion, groundingdino_clipreid_set_text–reid_set_qwen_edit_proxy and retrieve_qwen25vl_rerank use the pinned
frozen Hugging Face ViT-B/32 from the archived RCR CLIP protocol, including letterbox
preprocessing and native text globals. The shared person selector retains RCR
FAFA's separate OpenAI ViT-B/32 pipeline.
See [Kaggle execution](docs/kaggle.md) and [paper comparison requirements](docs/paper_protocol.md).

reid_set_qwen_edit_proxy needs completed groundingdino_clipreid_set and qwen_image_edit_clip source runs. retrieve_qwen25vl_rerank needs completed groundingdino_clipreid_set_text. The configured
order used by `--all` places these sources before their dependents:

```bash
python run_baseline.py --all --rcr-detection-cache /path/to/rcr/cache/detections
```

An unavailable checkpoint returns a nonzero status and produces no substitute
scores. Word4Per needs independently reproduced Stage-2 weights, training config and
external-data provenance receipt. Instruct-ReID selects its unmatched penalty
on complete val in native squared-distance space. Large
editor/VLM methods also need their documented storage and GPU resources.

The runner creates `.baseline_venvs/<method>/` and reuses it while requirements
match. `--skip-install` requires a prepared environment. `--force-checkpoint`
asks the selected checkpoint preparer to refresh supported artifacts.

## Scores and reporting

```text
runs/<method>/scores.npy
runs/<method>/run.json
outputs/<method>/metrics.json
outputs/<method>/run.json
tables/table1_main.csv
tables/table2_cases.csv
```

Scores are finite, descending similarities with shape `(queries, gallery)`.
They retain the reference column; eligible rankings exclude the reference.
Ties preserve gallery order. R@K means at least one positive in the first K
results. Full-mAP is query weighted; Macro-Full-mAP weights present cases equally.

Image content, manifests and inherited score artifacts are checked before
comparison. Evaluation binds metrics to the exact score bytes and evaluated
run metadata. Historical results without that binding are excluded from tables.
After changing a protocol, configuration or checkpoint, rerun inference and
evaluation instead of attaching existing scores to new metadata.

```bash
python run_baseline.py --tables-only
python -S build_tables.py --check
```

Tables-only reads evaluated artifacts without models or image scans. See
[reporting checks](docs/reporting.md) and [paper comparison requirements](docs/paper_protocol.md).

## Validation and development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m compileall -q cpr_baselines cpr_person methods scripts tests *.py
python -m pyflakes .
```

CPU tests validate contracts, matching, leakage boundaries, cache invalidation,
artifact consistency and reporting. With `CPR_TEST_RCR_REPO=/path/to/rcr`, they
also compare the val/test import, split hashes and metrics with RCR. Historical
FAFA selector and Partial SetMatch parity use `CPR_TEST_RCR_LEGACY_REPO`.
Native pretrained GPU inference requires real model assets and gallery images;
passing CPU tests does not certify accuracy.
See [Kaggle parity checks](docs/kaggle.md#direct-parity-tests) and
[paper comparison requirements](docs/paper_protocol.md).

For a new method, follow [the integration guide](docs/adding_baselines.md).
Keep model scoring in its method directory and shared benchmark rules in the
common modules. Checkpoint/network preparation belongs in `download_checkpoint.py`.
