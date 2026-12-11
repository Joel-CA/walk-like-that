# Classifier review — 2026-10-23

cluster job **13323832** completed successfully (exit 0:0, **7m37s**). Runtime preflight verified the source snapshot, dataset, clip partitions and CUDA; **21 tests passed**. All 20 classifier epochs finished. [W&B run](https://wandb.ai/<wandb-entity>/walk-like-that/runs/5vr9pd9t).

The checkpoint selected by maximum validation macro accuracy was **epoch 16**, not the last epoch. W&B's final validation summary describes epoch 20; the selected checkpoint and `classifier.validation.json` contain epoch 16's validation results.

| Partition | Macro accuracy | Window accuracy | Cross-entropy | Windows |
| --- | ---: | ---: | ---: | ---: |
| Validation, selected epoch | 91.25% | 91.78% | 0.2953 | 31,674 |
| Test, scored after selection | 89.63% | 89.71% | 0.3523 | 32,172 |

The review recomputed macro/micro/per-style accuracy from the confusion matrices and verified the checkpoint checksum, manifest checksum, selection rule and checkpoint/report agreement. Local checkpoint/report/log: `runs/carc/classifier_validation/`.

## Limitations and decision

**Freeze this classifier with limitations for paired comparisons.** Do not use it as proof of faithful reproduction on every style, or compare its raw scores directly with the authors' unspecified classifier. This is a review judgment, not a retrospectively claimed predeclared accuracy threshold. There is no test-driven classifier retraining, split retry, or removal of poorly classified styles.

Seven styles have test accuracy below 50%:

| Style | Test accuracy |
| --- | ---: |
| Kick | 0.00% |
| Crouched | 4.65% |
| StartStop | 5.81% |
| SpinAntiClock | 22.59% |
| Rushed | 28.03% |
| WiggleHips | 43.91% |
| TwoFootJump | 44.06% |

Sixteen styles are below 80%. Frequent confusions include StartStop→Lunge (258 windows), WiggleHips→Robot (218), TwoFootJump→BouncyRight (174), and LimpLeft→LimpRight (164). Validation has different weaknesses, including Lunge at 0%. One held-out clip per style can change the movement-type distribution substantially; neighboring windows are correlated, so 32,172 windows are not 32,172 independent generalization trials.

Report all styles, the real-data classifier scores, and visual comparisons alongside generated accuracy/FID. Transition success uses any destination prediction after switching, as described in the paper; false-positive labels can inflate this metric, so also report post-switch window accuracy and latency. Accuracy and FID share this classifier and do not independently validate each other.

The frozen receipt is [classifier_frozen_v1.json](classifier_frozen_v1.json). Checkpoint SHA-256: `3b115bce6309c2a992df64876c6ca57273c634db6614601cf53015d8d84f8b66`. Its two allowed pickle hashes were separately checked to have identical full motion/preprocessing content and skeleton hashes on local and cluster machines; only filename prefixes/historical serialization differ. Evaluation requires the receipt to use the cluster checkpoint with the local pickle, rather than bypassing provenance checks.

If a better classifier becomes necessary, treat it as a separate evaluator version with a new untouched evaluation design. Preserve this checkpoint and the original test report.
