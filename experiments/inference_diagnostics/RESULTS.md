# Completed diagnostics and training decision

All tasks in array 13218783 completed with exit code 0:

| Task | Work | Runtime |
| --- | --- | --- |
| 0 | Epoch-26 attention sweep | 51:05 |
| 1 | Epoch-28 attention sweep | 39:43 |
| 2 | Reference diagnostics, both checkpoints | 1:07:53 |

Both sweeps contain all 12 settings and 1,152 rollouts. Each reference report
contains 72 cases, 864 rollouts, and 2,592 stage records. Metrics are finite.
The epoch-28 report was pending at the start of the review; the decision below
uses its completed report and video as well as epoch 26.

## Keep the current inference biases

Neither sweep found a setting meeting the predeclared improvement and quality
gates. Retain style bias +2 and history bias -1. With history bias zero, the
lowest held-out pose error improves only about 2.8% at epoch 26 and 1.8% at epoch
28, versus the required 15%. Increasing style bias to 4 generally worsens tracking
and sliding. No defaults were changed on the strength of these small proxy gains.

W&B: [epoch 26 sweep](https://wandb.ai/<wandb-entity>/walk-like-that/runs/vg8qn0qz),
[epoch 28 sweep](https://wandb.ai/<wandb-entity>/walk-like-that/runs/bieyedhg).

## The held-out style error exists before long autoregression

The following epoch-28 results use 150-frame same-clip references, correct history,
recorded native commands, two target windows per style, and three noise seeds.
Reference width is a distribution statistic, not a phase-aligned target.

| Style | Reference wrist span (m) | Sampled block span (m) | Ten-second span (m) | Block native-target feature MSE |
| --- | ---: | ---: | ---: | ---: |
| Neutral | 0.513 | 0.516 | 0.521 | 0.00298 |
| Zombie | 0.623 | 0.615 | 0.625 | 0.00255 |
| Aeroplane | 1.325 | 0.979 | 0.984 | 0.01073 |
| Dinosaur | 0.309 | 0.419 | 0.425 | 0.01291 |

Epoch 26 shows the same pattern: Aeroplane spans 0.979 m in the sampled block and
0.982 m in the rollout. Using native commands therefore does not resolve the
weak extension. Known-style single-block outputs and wrong-reference controls
support testing the objective/generalization bottleneck before a fresh-model
memorization test. This is an inference from the diagnostics, not proof that a
particular loss weight is the cause. Native-target MSE also includes phase error.

Clip-disjoint embedding retrieval with 150-frame references finds the correct
style for 84.9% of seen-style queries and 87.5% of held-out queries at epoch 28
(84.4% and 87.5% at epoch 26). There are only eight held-out queries at this length.
This suggests the encoder has useful style information; retrieval is not a
generated-motion style classifier score and does not establish disentanglement.
Same-action pools have no same-style cross-clip candidates, so no misleading
accuracy is reported for that impossible retrieval condition.

W&B: [epoch 26 reference diagnostic](https://wandb.ai/<wandb-entity>/walk-like-that/runs/78la0ljq),
[epoch 28 reference diagnostic](https://wandb.ai/<wandb-entity>/walk-like-that/runs/3747ivo5).

## Proceed with the bounded loss comparison

The source-checkpoint gradient audit covers 30 training-only windows from 15 styles.
The current weighted velocity gradient norm is 0.0333 versus 0.0202 for
reconstruction. Legacy height-contact gradients are zero. Activating velocity
contact at weight 0.1 would produce a component norm around 0.2325 on these windows;
weight 0.01 gives 0.0233. Component gradient norms are not additive and the audit
does not prove which objective will generalize better.

The reference-velocity mask selects 49.8% of ankle-frame pairs, concentrated near
stance-height plateaus in the inspected examples. This supports testing the
smaller contact weight while retaining its status as an ankle-contact heuristic.

Proceed with [the three-arm protocol](../loss_ablation/README.md): unchanged
control, velocity_weight=0.03, and velocity contact with foot_weight=0.01. All fork
the same low-rate epoch-26 checkpoint and run three epochs through epoch 29 at
learning rate 3e-5. Preserve optimizer/RNG state and evaluate every epoch using
the same full benchmark. Save and log ten-second validation videos in addition
to the existing short previews. Compare the common endpoint and the predeclared
quality gates, not total losses across objectives.

The downloaded reports, reviewed-file hashes, audit, plots and representative
videos are in ignored `runs/carc/inference_review/`. `summary.json` contains both
completed reference diagnostics, and `analyze.py` reproduces the summary plots.
