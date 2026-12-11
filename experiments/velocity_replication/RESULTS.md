# Final replication review — 2026-10-21

**All six tasks completed successfully. Keep velocity 0.03 experimental.** Its
held-out denoising and wrist-width improvements reproduce in all three paired
continuations, but no pair meets the predeclared 10% whole-pose improvement gate.
The expanded diagnostics show effective reference conditioning with persistent
arm-direction/height errors, including before long autoregressive rollout.
Prioritize a small reconstruction/overfit diagnostic before a longer retrain.

## Verified completion

Checked cluster accounting and the user queue at **12:30 PDT, October 21**. The queue
is empty; every task has Slurm state COMPLETED and exit code 0:0. All six W&B runs
are finished. The final task ended at 06:27:44 PDT. No resubmission was necessary.

| Task | Work | Runtime | W&B |
| --- | --- | --- | --- |
| 13262485_0 | Seed 2027 control | 2:09:04 | [wft2dsf4](https://wandb.ai/<wandb-entity>/walk-like-that/runs/wft2dsf4) |
| 13262485_1 | Seed 2027 velocity 0.03 | 2:02:24 | [ronz125a](https://wandb.ai/<wandb-entity>/walk-like-that/runs/ronz125a) |
| 13262485_2 | Seed 2028 control | 1:59:07 | [u6ok4zfh](https://wandb.ai/<wandb-entity>/walk-like-that/runs/u6ok4zfh) |
| 13262485_3 | Seed 2028 velocity 0.03 | 2:18:24 | [vabuuk6p](https://wandb.ai/<wandb-entity>/walk-like-that/runs/vabuuk6p) |
| 13262485_4 | Original control reference diagnostic | 0:55:51 | [tsunypxe](https://wandb.ai/<wandb-entity>/walk-like-that/runs/tsunypxe) |
| 13262485_5 | Original velocity reference diagnostic | 0:54:20 | [otz5rpis](https://wandb.ai/<wandb-entity>/walk-like-that/runs/otz5rpis) |

All six logs contain **20 passed startup tests**, including CUDA cases. Each of
the four training jobs completed epochs 27–29, 392,947 samples per epoch and
36,840 total updates, ending at step 356,120. All twelve new evaluation reports
have 24,576 denoising predictions, 48 clip scores and 96 rollouts, matching
manifests, unique rollout identities and finite metrics/raw denoising errors.
Their twelve long videos and twelve short previews are listed in W&B. Both
reference diagnostics completed all **88 cases, 1,584 rollouts and 4,752 stage
records**, with paired cases, expected checkpoint hashes and finite measurements.
Their reference-condition videos are also in W&B.

Reports, videos, sampled frames, selected raw diagnostic rollouts, training raw
rollouts, scheduler accounting, logs and W&B histories are saved locally under
`runs/carc/velocity_replication/review/`. Full diagnostic raw arrays and model
checkpoints remain on cluster. This review did not download new model checkpoints.

## Fixed epoch-29 comparisons

Percent change of velocity 0.03 versus its matched control (velocity weight 0.1).
Lower is better. Rollout quantities use held-out styles, common history, both
reference windows, three noise seeds and straight/turning commands.

| Metric | Original continuation | Seed 2027 | Seed 2028 |
| --- | ---: | ---: | ---: |
| Held-out denoising MSE | -8.80% | -7.13% | -8.66% |
| Whole-pose mean error | -5.76% | -2.35% | -5.21% |
| Wrist-span error | -45.10% | -46.01% | -43.74% |
| Position tracking error | -16.71% | -23.98% | -31.55% |
| Heading error | +2.52% | **+21.81%** | -15.38% |
| Bone-length error | -24.35% | -24.16% | -23.56% |
| Ankle sliding proxy | +3.12% | +3.26% | +7.16% |
| Failed predeclared gates | Pose | Pose, heading | Pose |

All three fail the >=10% pose-improvement gate. Seed 2027 additionally exceeds
the 10% heading-regression limit; this is approximately 0.159 degrees absolutely.
All other predeclared gates pass, including each held-out style's pose
non-regression test. No threshold, seed or endpoint was selected after seeing
these results. Candidate whole-pose errors are 5.745, 6.029 and 6.030 cm.

Denoising improves for both held-out styles and all three evaluation noise seeds
in every pair. Paired, style-stratified clip-bootstrap 95% intervals for MSE
(candidate minus control, 2,000 resamples) are:

| Pair | MSE difference interval |
| --- | --- |
| Original | [-0.0007414, -0.0005483] |
| Seed 2027 | [-0.0006138, -0.0004142] |
| Seed 2028 | [-0.0007255, -0.0005381] |

These intervals describe evaluation-clip variation within two fixed styles, not
uncertainty over training seeds or unseen styles. The three pairs share the same
pretrained epoch-26 initialization; only continuation randomness varies.
Aeroplane and Dinosaur are development/validation styles after these repeated
experiments, not an untouched final test set.

Seen-style checks also matter. Seen aggregate heading changes are +31.62%,
+34.08% and -6.85%, so the heading cost is not consistent across seeds. Neutral
position error changes +16.98%, +9.66% and -3.19%. Neutral sliding rises in all
three pairs (+8.03%, +13.71%, +17.54%), despite passing the aggregate held-out
sliding guardrail. This is a real tradeoff concealed by aggregate pose gains.

Training is progressing. All four epoch-mean training losses decrease. For the
new seed-2028 candidate, reconstruction falls 0.002987 -> 0.002914 -> 0.002876,
while raw velocity error rises 0.04440 -> 0.04579 -> 0.04612. Validation MSE falls
0.006654 -> 0.006618 -> 0.006568, ending 8.66% below control (0.007191). Lower
velocity weighting trades velocity accuracy for reconstruction accuracy. Total
losses with different weights are not directly comparable measures of quality.

## What the reference diagnostics establish

These are the **original epoch-29 checkpoints**, not the replication-seed models.
Each stratum below averages two target windows and three noise seeds. All target
clips are forward walking; BW/SW describe the supplied reference action. Pose
statistics use the same full-length target-style FW anchor for every condition,
not phase-aligned ground truth. Cross-action pose differences alone do not prove
failure. High-noise denoising contains target information and uses different
attention biases from full sampling, so its comparison with sampling is descriptive.

**Conditioning is active; these results do not establish complete paper fidelity.**
Wrong-style references produce much larger target-style pose errors. At 150
reference frames, common history, straight commands and ten-second rollout:

| Target | Control: correct / wrong reference, cm | Velocity: correct / wrong reference, cm |
| --- | ---: | ---: |
| Neutral | 1.62 / 7.25 | 1.49 / 8.44 |
| Zombie | 4.99 / 13.51 | 3.67 / 14.62 |
| Aeroplane | 7.46 / 12.20 | 7.09 / 12.35 |
| Dinosaur | 4.72 / 8.68 | 4.39 / 10.27 |

The BW/SW controls retain the candidate's main arm-width improvement. Aeroplane
wrist-span error changes from approximately 34.45/34.55 cm to 17.80/17.33 cm for
BW/SW references. But arm mean-pose error only changes 12.82/12.81 -> 12.14/12.23
cm. With same-clip references it changes 12.78 -> 12.24 cm. Wider arms do not
mean the complete arm pose matches. Dinosaur's SW-reference pose error barely
improves (5.82 -> 5.78 cm), compared with 4.72 -> 4.39 cm for FW references.

**The remaining discrepancy is not confined to long-rollout drift.** With native
commands, matched history and a 150-frame same-clip reference, Aeroplane arm
mean error is 10.71 -> 8.41 cm in high-noise prediction, 11.92 -> 10.67 cm in a
single sampled block, and 12.68 -> 11.97 cm in rollout. Candidate wrist vertical
mean offsets against the fixed anchor remain about -26.6/+23.0 cm (left/right)
in the sampled block and -28.5/+25.8 cm in rollout. This warrants checking the
reference/coordinate representation and directional reconstruction; it does
not by itself demonstrate a coordinate bug, because the anchor is a disjoint
motion segment.

Even seen Zombie has residual arm-forward discrepancy: approximately 19.93 ->
12.37 cm in native/matched single-block generation and 19.35 -> 11.78 cm in
rollout. Neutral native/matched single-block feature MSE is about 0.00326 ->
0.00308; Zombie is 0.00281 -> 0.00210. There is useful learning, with incomplete
reproduction of the reference pose. The sampled diagnostic frames agree with
persistent upper-body differences; static frames cannot establish smoothness.

**Longer references and matched history are not sufficient remedies.** For
same-clip straight/common rollouts, changing reference length 30 -> 150 moves
candidate Aeroplane pose error only 7.12 -> 7.09 cm and Zombie 3.65 -> 3.67 cm.
Native/matched Aeroplane rollout error is 6.90 cm versus 7.09 cm under
straight/common, so correcting history and command mismatch does not remove
its upper-body discrepancy.

Heading is command dependent. Original candidate Aeroplane common-history yaw
error improves under native commands (0.02697 -> 0.02262 rad), but worsens under
turning (0.02433 -> 0.02746). Neutral improves under native commands (0.03915 ->
0.03654), but worsens under straight (0.01262 -> 0.01778) and turning
(0.01888 -> 0.02300). Thus a single pooled heading number conceals useful detail.

Clip-disjoint, different-action embedding retrieval at 150 frames is unchanged
for seen styles (91.33%). Held-out retrieval changes 62.5% -> 75%, but this is
only **5/8 -> 6/8 queries** across two styles. It is not generated-motion style
classification accuracy and does not establish broad cross-action generalization.

## Recommended next work

1. **Keep the existing baseline and velocity 0.03 as separate experimental
   checkpoints.** Do not promote 0.03, combine it with a contact-loss change, or
   launch an epoch-100 continuation based on lower aggregate loss. The replicated
   benefits are useful, but all three pairs fail the stated pose objective.

2. **Prioritize a bounded known-style reconstruction/overfit diagnostic.** First
   render a Neutral/Zombie clip through the exact preprocessing, local-coordinate,
   reconstruction and preview path; compare directly with the source motion and
   with a separate reference segment. Then freeze a small set of seen-style
   windows and noise seeds, use native commands/matched histories, and compare
   full-objective versus reconstruction-only fine-tuning from the same checkpoint
   for a fixed budget such as 2,000 updates each. This is a proposed diagnostic,
   not a production configuration. Log before/after and intermediate videos,
   exact-target per-joint errors, denoising by timestep, sampled blocks and
   ten-second rollouts. Keep held-out styles out of this training set.

   The decision is whether known targets can be reproduced: if source-motion
   reconstruction is wrong, fix that path first; if target denoising cannot
   improve strongly on a tiny set, inspect representation/objective/conditioning;
   if denoising succeeds but sampled blocks fail, isolate sampler/guidance; if
   blocks succeed but rollouts fail, focus on history/control accumulation.
   The existing disjoint-anchor pose proxy must not be used as an exact-target
   memorization score. Define numerical tolerances after measuring source-motion
   round-trip error and before running this diagnostic.

3. **If that sanity check succeeds, test velocity 0.05 as a limited compromise.**
   Use the same epoch-26 fork, seeds 2027/2028 and fixed epoch-29 evaluation. The
   completed 0.1/0.03 pairs can serve as controls only if code, data, optimizer and
   evaluation protocols remain identical; otherwise rerun matched controls.
   Retain the existing pose/control gates and explicitly monitor Neutral sliding,
   arm direction and per-command heading. This is a hypothesis, not a claim that
   interpolation will solve the remaining style error. Broader style evaluation
   and longer training should follow evidence of improvement on these checks.

No new jobs were submitted and no training defaults changed during this review.

## Reproduction and artifacts

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl \
  python experiments/velocity_replication/analyze.py \
  --review runs/carc/velocity_replication/review \
  --original runs/carc/loss_ablation/review/results

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl \
  python experiments/velocity_replication/analyze_references.py \
  --review runs/carc/velocity_replication/review
```

`comparison.json` and `paired_comparison.png` contain all three complete pairs,
predeclared gates, clip-bootstrap intervals, epoch metrics and report hashes.
`reference_comparison.json` and `reference_comparison.png` preserve the full
style/condition/length/history/command/stage breakdown. The latter plot shows
150-frame straight/common rollouts only. Both scripts completed with validation
assertions enabled. Final state/provenance is recorded in `review_status.json`,
`scheduler_status.txt` and `../jobs.json` within the ignored local run directory.
