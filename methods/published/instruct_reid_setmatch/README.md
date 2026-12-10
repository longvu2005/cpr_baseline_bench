# instruct_reid_setmatch. Instruct-ReID + Partial SetMatch

Official language-instructed fusion encoder, neutral gallery instruction and unnormalized native negative-squared-Euclidean scoring are retained. The predeclared unmatched distance cutoff is explicitly uncalibrated; optional independent calibration is checkpoint-bound.

The shared CPR adapter supplies ordered RCR BPJDet-S body boxes and crops,
SigLIP2 Base/16-256 Hungarian anchors with disjoint member expansion, explicitly flagged
full-image fallbacks, and rectangular Partial SetMatch with mean aggregation.
This is a benchmark adaptation of native representation/scoring. No evaluation
identities, positive sets or annotation boxes select people.

```bash
python run_baseline.py instruct_reid_setmatch --rcr-detection-cache /path/to/rcr/cache/detections
```

Outputs remain `runs/instruct_reid_setmatch/scores.npy` and `run.json`.
The unchanged evaluator handles reference-image exclusion and official positives.

Read [the shared protocol and complete method table](../../../docs/baselines.md)
for exact thresholds, unmatched references, Kaggle cache inspection/reuse,
installation, validation, dependencies, calibration and optional native smoke tests.

Shared detection reads RCR's existing `cache/detections/index.pt`.
See the [benchmark detection setup](../../../docs/baselines.md#detection-and-crop-convention).

The shared SigLIP2 selector is calibrated once on VAL and frozen for TEST.
The complete adapted row is therefore `CPR Supervision: Val only`; native
retrieval weights remain frozen. All person methods share the same calibration
receipt, body candidates and Subject memberships.
