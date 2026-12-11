# Completed learning-rate comparison and next experiments

Both Slurm tasks completed with exit code 0 after six full epochs (25–30):

| Job | Learning rate | Runtime | W&B |
| --- | --- | --- | --- |
| 13213946_0 | 1e-4 | 4:05:56 | [j583ncib](https://wandb.ai/<wandb-entity>/walk-like-that/runs/j583ncib) |
| 13213946_1 | 3e-5 | 4:12:26 | [3gm89rvq](https://wandb.ai/<wandb-entity>/walk-like-that/runs/3gm89rvq) |

Both selected the same epoch-24 continuation checkpoint, used V100 GPUs, and
retained the optimizer/RNG state. W&B confirms the intended learning rates and
392,947 training samples per epoch. Each of the 12 epoch reports contains all
24,576 denoising predictions and 96 rollouts; manifests match and metrics are finite.

## Decision

Use **3e-5 as the provisional learning rate for further controlled fine-tuning**.
Keep epoch 26 as the development candidate under the existing denoising/pose/drift
selection rule, and epoch 28 as the best-denoising comparison checkpoint. Preserve
epoch 24 as the control. These are candidates for investigation, not a claim that
the remaining style or contact problems are solved. Run inference diagnostics
before another long training continuation or a full restart.

The epoch-26 candidate has the lowest MSE among checkpoints passing the existing
paired-interval and <=10% pose/drift degradation rule relative to epoch 24.
It nevertheless has a **15.3% higher ankle-sliding proxy**, which was not part of
that original selection rule. Epoch 28 has better MSE but **11.8% more position
drift**, failing the original drift guardrail. Neither is an unqualified winner.

## Measured results

Lower is better for all table columns. Rollout metrics use common Neutral history
and average over both validation styles, both reference windows, three seeds, and
straight/turning commands. Position error is mean drift over 10 seconds, not final
displacement. Pose error is the reference/generated pose-mean proxy, not style accuracy.

| Checkpoint | Held-out MSE | Change vs epoch 24 | Pose error (cm) | Position drift (cm) | Ankle sliding proxy (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original epoch 18 | 0.007432 | -2.9% | 6.13 | 2.74 | 0.339 |
| Continuation epoch 24 | 0.007651 | baseline | 6.22 | 2.64 | 0.346 |
| 1e-4, epoch 30 | 0.007274 | -4.9% | 6.63 | 2.43 | 0.358 |
| 3e-5, epoch 26 | 0.007200 | -5.9% | 6.35 | 2.64 | 0.399 |
| 3e-5, epoch 28 | **0.007072** | **-7.6%** | 6.16 | 2.95 | 0.384 |
| 3e-5, epoch 30 | 0.007215 | -5.7% | 6.43 | 2.84 | 0.374 |

Training epoch means decrease monotonically: 0.007945 -> 0.007685 at 1e-4, and
0.007484 -> 0.007308 at 3e-5. Lower-rate seen-style diagnostic MSE is better at
every matched epoch. Held-out MSE is better at five of six matched epochs.
However, the epoch-30 paired clip bootstrap interval for low-rate minus high-rate
MSE is [-0.000185, +0.0000679], so that final-checkpoint comparison is inconclusive.

At epoch 28 the lower-rate improvement over epoch 24 has a paired 95% clip-bootstrap
interval of [-0.000647, -0.000508], and versus epoch 18 of [-0.000564, -0.000170].
All three evaluation noise seeds improve. These intervals describe variation
across clips within two fixed styles, not across training seeds or unseen styles;
selecting the best of six epochs also makes this an exploratory comparison.

Aeroplane denoising improves more than Dinosaur: at low-rate epoch 28, their MSEs
are 0.005830 and 0.008315, compared with 0.006477 and 0.008387 at epoch 18.
The aggregate gain therefore does not establish broad unseen-style progress.

## What the style diagnostics show

The style condition is active. At low-rate epoch 28 and the noisiest diffusion
step, held-out matched-reference MSE is 0.007271 with history; the wrong-style
reference raises it to 0.020194 (2.78x). Without history the corresponding values
are 0.017342 and 0.101808 (5.87x). This establishes sensitivity to the reference;
it does not establish that the embedding captures style independently of content.

Saved rollout poses still show attenuated Aeroplane arm extension. For the fixed
seed-101, first-reference, straight-command 10-second example, reference wrist
separation averages 1.331 m, versus 0.957 m at epoch 24, 0.982 m at low-rate epoch 26,
and 0.983 m at low-rate epoch 28. This is a descriptive single-example diagnostic,
not a whole-validation style score or a phase-aligned reconstruction comparison.
The held-out pose-mean metric at epoch 28 is almost unchanged from epoch 18.

Both refinement runs retain the legacy height-based contact mode. W&B confirms
contact_fraction=0 and foot loss=0 throughout. The velocity-contact experiment
activated that loss but worsened denoising; this rejects that particular
configuration, not contact supervision in general. The current velocity and
foot terms use m/s and a different reduction from the pinned CAMDM reference's
frame-displacement losses. Their weights require calibration on this representation.
At the final low-rate epoch, the weighted velocity term contributes approximately
54% of total loss, reconstruction 44%, and consistency 2%; foot contributes zero.

## Next batch, in priority order

1. **Inference attention sweep — two evaluation jobs, no training.** Use low-rate
   epochs 26 and 28, one checkpoint per job. Sweep style bias {0, 1, 2, 4} and
   history bias {0, -1, -2}; the existing (+2, -1) is the control. Reuse the 96
   rollout cases, exact references, seeds, and commands (1,152 rollouts per job).
   Save every setting's metrics and representative videos. Add per-style arm
   statistics and time-resolved style errors at 1/3/10 seconds to avoid hiding
   style decay inside an average. Keep correction fixed. Request one GPU per
   task, max two concurrent, with an initial two-hour cap per task; this is a
   compute bound, not a measured runtime estimate. Gate the next stage on complete
   results rather than timeout-truncated comparisons.

   Predeclare a useful result as >=15% lower held-out pose-mean error with neither
   held-out style worsening, <=10% worse position/yaw errors and sliding proxy,
   and no apparent contact improvement caused by losing contact. Inspect videos
   for pose distortion and transitions. This is a development gate; the metrics
   remain proxies. If no setting qualifies, retain (+2, -1).

2. **Reference and rollout diagnostic — one bounded evaluation job.** With the
   same checkpoints, compare high-noise denoising, complete one-block diffusion
   sampling, and ten-second autoregression. Test matched vs common history,
   same-clip vs different-clip/same-style references, and matched vs wrong-style
   references. Stratify reference lengths 30/90/150 and native recorded root
   trajectories vs the 0.8 m/s command. Match target windows and random seeds
   within each comparison. Inspect style embeddings across locomotion directions
   and speeds, using clip-disjoint references and balanced style counts.

   This distinguishes good one-block style that decays during autoregression
   from an encoder/content-confounding problem already present in denoising.
   Same-style references from different clips are an evaluation diagnostic;
   the paper's same-sequence dual-window training remains the baseline.

3. **If the diagnostics still indicate a training limitation, a short loss
   ablation — three jobs, three epochs each.** Fork low-rate epoch 26 with identical
   optimizer/RNG state and 3e-5 learning rate. Compare the unchanged control,
   velocity_weight=0.03 (from 0.1), and foot_contact_mode=velocity with foot_weight=0.01
   (velocity_weight remains 0.1). Each arm changes one loss choice relative to the
   control; these are implementation ablations, not paper-specified settings.
   First log per-term gradient contributions on fixed training batches and verify
   the contact mask against motion frames. If that audit reveals a units/reduction
   defect, correct it and revise the predeclared arms before submitting them.
   Reuse complete validation and per-epoch videos. Three epochs cost roughly two
   GPU-hours per arm based on this batch; cap concurrency at two and allow a
   three-hour wall limit per arm.

   Promote an arm only if it improves the intended rollout quality and preserves
   denoising/control guardrails. Do not compare raw total losses across objectives.
   Repeat the winning comparison with independent training seeds before scaling.

If matched-reference single-block samples cannot reproduce even known styles,
insert a small fresh-model memorization check using only training styles (for
example Neutral/Zombie/Chicken/Old, fixed windows, 2,000–5,000 updates) before
large retraining. Separate its diagnostic outputs from held-out benchmarks.
A failed short check calls for further implementation/data investigation; it
does not itself prove that the architecture lacks capacity.

A full restart becomes justified by a confirmed representation/data/objective
correction or a small-scale result that cannot be achieved by fine-tuning. Current
evidence supports neither an automatic run to epoch 100 nor discarding all weights.
Reserve additional styles as an untouched test split for any future from-scratch
training; Aeroplane/Dinosaur are now development validation. New training runs
must preserve the selected split and use a verified code snapshot on cluster.

## Artifacts and provenance

Remote source/results root:
`$REMOTE_REPO/runs/lr-refinement-20261017-v2`.
Candidate weights are `training/lr_3e5/epoch_0026.pt` and `epoch_0028.pt` below it.
The source snapshot and original manifests are described in `README.md` here.

Downloaded review artifacts live in ignored `runs/carc/refinement_review/`:
`analysis.json`, `learning_rate_comparison.png`/`.pdf`, `per_style.png`,
`pose_comparison.png`, `checkpoint_comparison.gif`, `wrist_diagnostic.json`,
all evaluation reports/denoising rows, and W&B epoch/config snapshots.
`analyze.py` and `visualize.py` reproduce the plots and saved-rollout comparison.
No new motion sampling is involved in the comparison GIF; it shows saved outputs
from the completed jobs against their exact reference windows.

This review defines follow-ups; no new training or evaluation jobs were submitted.
