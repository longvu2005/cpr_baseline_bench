# Structured Caption Retrieval + Partial SetMatch

Run from the repository root:

```bash
python run_baseline.py structured_caption_retrieval --rcr-detection-cache /path/to/rcr/cache/detections
```

Standalone preparation/inference also accepts `--config`:

```bash
python methods/simple/structured_caption_retrieval/download_checkpoint.py
python methods/simple/structured_caption_retrieval/run.py
python evaluate.py --method structured_caption_retrieval
python build_tables.py
```

See [the integration guide](../../../docs/additional_baselines.md) for the exact protocol, asset requirements, fairness rules and test limits. Weights are downloaded separately; there is no substitute model or fabricated score if an artifact is missing.

The shared SigLIP2 selector is calibrated once on VAL and frozen for TEST.
The complete adapted row is therefore `CPR Supervision: Val only`; native
retrieval weights remain frozen. All person methods share the same calibration
receipt, body candidates and Subject memberships.
