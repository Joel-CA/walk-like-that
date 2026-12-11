# Classifier validation protocol v1

Declared 2026-10-23 before training the full classifier. This is a measured evaluator candidate, not automatic acceptance of the classifier or a reconstruction of the authors' unspecified architecture.

## Fixed partitions

Manifests: `classifier_manifest_local.json` and `classifier_manifest_carc.json`. The dataset file checksum differs because the historical local/cluster pickles store different filename prefixes; the canonical clip assignments are identical. Preflight checks the exact checksum and all metadata.

With seed 20261023, sort canonical filenames and choose one complete validation clip and one complete test clip independently within each of the 100 styles. Train on the remainder. Reject duplicate/overlapping clip assignments, missing classes, altered lengths, ambiguous filenames and label mismatches. Do not shuffle overlapping windows across partitions. Diffusion holdout styles are included as classifier classes: the evaluator must recognize them, but its weights are not used to train the diffusion model.

| Partition | Clips | Non-overlapping 8-frame windows |
| --- | ---: | ---: |
| Training | 610 | 189,327 |
| Validation | 100 | 31,674 |
| Test | 100 | 32,172 |

At 30 FPS, round(0.25 * FPS) = 8 frames (about 0.267 seconds); this discretization is documented. Each window is encoded in its first frame's heading coordinates. The partition may hold out movement types unevenly; report per-style errors and confusion rather than only micro accuracy. No style-dependent split retries are allowed after seeing accuracy.

## Training and selection

- Existing architecture: two Conv1d layers of width 128, kernel 3, GELU, temporal mean pooling, then 100-way classification. Penultimate 128 features are used for FID. This is an implementation assumption.
- Fresh seed 42, Adam 1e-4, batch 128, 20 epochs. All epochs finish; choose maximum **validation macro accuracy**, earliest epoch on ties.
- Score test clips once after selection, and save per-style accuracy, confusion matrix, window counts and loss. Test performance is not used to select weights or retune this run.
- CPU window caching changes execution cost, not preprocessing or partitions. Preallocation requires about 2.8 GB for all windows, in addition to the raw dataset and framework memory.
- Save the exact manifest, canonical JSON hash, selected epoch, validation/test reports, architecture and checkpoint hash. W&B records validation/test summaries and final selected artifact.
- Evaluation with `--require-validated-classifier` rejects legacy classifiers. For validated checkpoints, real FID features come only from the classifier's separate test clips; this additional separation is a documented methodological choice, not an asserted paper requirement.

Low classifier accuracy or systematic action/style confusions make generated-motion accuracy/FID unreliable. This run measures that suitability; no threshold is inferred from training accuracy and no model is accepted automatically. Further classifier development would require preserving or replacing an untouched final evaluator test set, rather than tuning against this test report.

## Commands

```bash
python -m walk_like_that.evaluation.classifier_validation \
  --data data/100style.pkl --output /new/path/manifest.json
walk-like-that train-classifier --data data/100style.pkl \
  --manifest experiments/reproduction/classifier_manifest_local.json \
  --output runs/reproduction/classifier.pt --epochs 20 --device cuda --cache-windows
```

cluster: `scripts/slurm/classifier_validation.slurm`, one V100, 4 CPUs, 32 GB, two-hour ceiling. Source/dataset/manifest verification and regression tests run first. Submission metadata is recorded under `runs/carc/classifier_validation/`. Diffusion baseline training remains deferred until evaluation/data protocols are ready.
