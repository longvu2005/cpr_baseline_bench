# basic_setmatch. BASIC + Partial SetMatch

Official BASIC CLIP, external corpora, LAION mean, projection, query expansion and polynomial scoring are retained. The existing official ranking-parity check still executes. The unmatched score is an analytic lower bound derived only from the official external resources.

The shared CPR adapter supplies ordered RCR BPJDet-S body boxes and crops,
SigLIP2 Base/16-256 Hungarian anchors with disjoint member expansion, explicitly flagged
full-image fallbacks, and rectangular Partial SetMatch with mean aggregation.
This is a benchmark adaptation of native representation/scoring. No evaluation
identities, positive sets or annotation boxes select people.

```bash
python run_baseline.py basic_setmatch --rcr-detection-cache /path/to/rcr/cache/detections
```

Outputs remain `runs/basic_setmatch/scores.npy` and `run.json`.
Query expansion uses up to 25 crops from other gallery images. The reference stays in the saved score matrix for the common evaluator.

Read [the shared protocol and complete method table](../../../docs/baselines.md)
for exact thresholds, unmatched references, Kaggle cache inspection/reuse,
installation, validation, dependencies, calibration and optional native smoke tests.

Shared detection reads RCR's existing `cache/detections/index.pt`.
See the [benchmark detection setup](../../../docs/baselines.md#detection-and-crop-convention).

The shared SigLIP2 selector is calibrated once on VAL and frozen for TEST.
The complete adapted row is therefore `CPR Supervision: Val only`; native
retrieval weights remain frozen. All person methods share the same calibration
receipt, body candidates and Subject memberships.
