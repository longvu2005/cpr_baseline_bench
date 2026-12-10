# retrieve_qwen25vl_rerank. Retrieve + Qwen2.5-VL Rerank

## Purpose

retrieve_qwen25vl_rerank is a benchmark-defined **retrieve-then-verify** baseline:

```text
groundingdino_clipreid_set_text first-stage retrieval
        ↓
full-gallery ranking
        ↓
Qwen2.5-VL verifies only top-K candidates
        ↓
rerank top-K
        ↓
append all remaining gallery images in unchanged groundingdino_clipreid_set_text order
```

It tests whether a strong generic MLLM can recover the remaining CPR errors by explicitly comparing the reference scene, full instruction, and candidate scene.

This is **not** a reproduction of PinPoint. PinPoint (CVPR 2026) is cited only as evidence that off-the-shelf MLLM reranking is a practical CIR evaluation direction.

## Models

- first-stage retriever: **CLIP-ReID Subject Set + Global SigLIP2 Text** (`groundingdino_clipreid_set_text`), using RCR BPJDet-S body boxes;
- verifier: `Qwen/Qwen2.5-VL-7B-Instruct`;
- Qwen checkpoint/revision is exactly shared with qwen25vl_rewrite_clip.

retrieve_qwen25vl_rerank introduces no learned CPR module.

## Verifier input

For every top-K candidate, Qwen receives:

1. the full canonical query/reference scene;
2. the full candidate gallery scene;
3. the canonical query-level `text` instruction;
4. one fixed verifier prompt shared across all four case types.

It does **not** receive `target_ids`, `full_positive_ids`, GT boxes, or GT identity labels during main inference.

The verifier must output:

```text
SCORE=N
```

where `N` is an integer from 0 to 100. Invalid output is treated as an error rather than silently guessed.

## Reranking rule

Qwen's score is normalized as:

```text
v = SCORE / 100
```

The groundingdino_clipreid_set_text branch is converted to a fixed rank prior inside top-K:

```text
r_j = 1 - j / (K - 1)
```

for zero-based groundingdino_clipreid_set_text rank `j`; when `K=1`, `r_0=1`.

Top-K candidates are reranked by:

```text
rerank_score = w * r_j + (1 - w) * v_j
```

where `w` is selected only on validation checkpoint score.

The raw scales of groundingdino_clipreid_set_text and Qwen are therefore never mixed directly.

## Complete full-gallery ranking invariant

retrieve_qwen25vl_rerank never lets a reranked top-K item fall below an item outside top-K.

For every query:

```text
final_order = reranked(top-K) + original_S6_order[K:]
```

The final permutation is converted to strictly descending rank-derived numerical scores before writing `scores.npy`. Therefore:

- every top-K candidate remains in the top-K block;
- images outside top-K keep exactly their original first-stage relative order;
- the evaluator still receives one finite full `queries × gallery` score matrix;
- the reference is excluded before top-K and gets a finite placeholder in the score matrix.

## Validation-only hyperparameters

```text
CPR Supervision: Val only
```

Both of these are chosen by **validation checkpoint score**:

- `top-K`;
- first-stage fusion weight `w`.

Default grids:

```text
K ∈ {5, 10, 20}
w ∈ {1.0, 0.9, ..., 0.0}
```

Ties are resolved by:

1. smaller K (cheaper);
2. larger first-stage weight (more conservative).

Separate manifests are required:

```text
data/val/gallery.jsonl
data/val/queries.jsonl
```

retrieve_qwen25vl_rerank requires the canonical val and test manifests from the same RCR import.

## First-stage requirement

retrieve_qwen25vl_rerank deliberately treats groundingdino_clipreid_set_text as a completed first-stage system. Run groundingdino_clipreid_set_text first:

```bash
python run_baseline.py groundingdino_clipreid_set_text --rcr-detection-cache /path/to/rcr/cache/detections
```

retrieve_qwen25vl_rerank then reuses:

- test groundingdino_clipreid_set_text `scores.npy`;
- groundingdino_clipreid_set_text validation ReID and CLIP-text branch caches;
- groundingdino_clipreid_set_text validation-selected alpha to reconstruct the exact validation groundingdino_clipreid_set_text first-stage scores.

This avoids silently training or changing the first-stage retriever inside retrieve_qwen25vl_rerank.

## Qwen verifier cache

Because MLLM verification is expensive, retrieve_qwen25vl_rerank caches Qwen scores.

Validation computes Qwen only for the maximum configured K once, then reuses subsets for all smaller K values.
Test inference computes only the selected K.

Cache fingerprints include:

- main/validation manifests;
- first-stage score artifact hash;
- Qwen prepared-marker hash;
- fixed verifier prompt;
- processor/generation settings;
- requested maximum K.

## Checkpoint preparation

`download_checkpoint.py` delegates to the existing qwen25vl_rewrite_clip Qwen checkpoint preparer so qwen25vl_rewrite_clip and retrieve_qwen25vl_rerank share exactly one pinned Qwen snapshot.
No model download occurs in `run.py`.

## Run

Recommended order:

```bash
python run_baseline.py groundingdino_clipreid_set_text --rcr-detection-cache /path/to/rcr/cache/detections
python run_baseline.py retrieve_qwen25vl_rerank --rcr-detection-cache /path/to/rcr/cache/detections
```

## Compute

retrieve_qwen25vl_rerank is intentionally **OPTIONAL / EXPENSIVE**.
With the default search grid, validation verifies only the maximum K=20 once per validation query. After K/w selection, the main benchmark verifies only the selected K candidates per query.

## Interpretation

retrieve_qwen25vl_rerank answers the objection:

```text
Maybe a cheap conventional retriever only needs a strong MLLM verifier on its shortlist.
```

If retrieve_qwen25vl_rerank becomes very strong, retrieval-plus-verification is an important conventional baseline. If it still fails, the remaining difficulty is not simply shortlist semantic verification.


Stage-2 input mapping and GROUP behavior are described in
[data/README.md](../../../data/README.md).

The shared SigLIP2 selector is calibrated once on VAL and frozen for TEST.
The complete adapted row is therefore `CPR Supervision: Val only`; native
retrieval weights remain frozen. All person methods share the same calibration
receipt, body candidates and Subject memberships.
