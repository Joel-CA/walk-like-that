# Three-epoch loss-weight ablation

Completed batch: [results and next recommendations](RESULTS.md).

This controlled fine-tuning batch follows the inference/reference diagnostics.
Both attention sweeps rejected all alternatives to (+2,-1). The completed epoch-26
and epoch-28 reference diagnostics show the held-out arm-shape error already in single-block generation,
including correct history and native trajectories. Known-style native single-block
reconstruction and wrong-reference controls support investigating generalization
and objective weighting before a fresh-model memorization experiment.

## Shared starting point

Every arm forks `lr_3e5/epoch_0026.pt` from the previous refinement batch:

- SHA256: `4608516ddf9b69cf1b683e6006936b11a26415cfc1d5e04f8337359c32004f34`.
- Completed epoch 26; optimizer step 319,280.
- Identical model, Adam moments, data order/noise RNG state, 98/2 style split,
  learning rate 3e-5, history masking 0.15, and remaining model configuration.
- Three full epochs: 27, 28, 29 (36,840 additional optimizer updates).
- One V100, four CPUs, 32 GB RAM, three-hour wall limit per task; at most two
  concurrent tasks. Expected runtime is approximately two hours per arm plus
  validation/video overhead, based on prior runs.

| Array task | Configuration | Change from control |
| --- | --- | --- |
| 0 | `control.yaml` | Same objective, including inactive legacy height contact |
| 1 | `velocity_003.yaml` | Velocity-loss weight 0.1 -> 0.03 |
| 2 | `contact_001.yaml` | Reference-velocity contact, foot-loss weight 0.01 |

The contact arm retains velocity_weight=0.1. No arm combines both modifications.
Configuration equality against the source checkpoint plus the declared changes
is checked before training. Each fork creates a separate W&B run. The control is
rerun to match the current source, hardware class, and evaluation configuration.

## Gradient/contact audit

`python -m walk_like_that.evaluation.loss_audit` audited the exact source checkpoint
on 30 fixed, training-only windows across 15 styles. It uses training-mode dropout
and history masking, seed 6241, and all eight diffusion timesteps. No optimizer
updates are performed. Component gradients are measured before clipping.

| Term and weight | Mean weighted gradient norm |
| --- | ---: |
| Reconstruction, 1.0 | 0.02022 |
| Velocity, 0.1 | 0.03329 |
| Velocity, 0.03 | 0.00999 |
| Consistency, 0.1 | 0.00522 |
| Legacy height contact, 0.1 | 0 |
| Velocity contact, 0.01 | 0.02325 |

Using the old contact weight 0.1 would give a component norm of approximately
0.2325, 11.5 times the reconstruction norm on this audit. The chosen 0.01 makes
it comparable instead. This is a calibration observation, not proof of a causal
explanation for the prior contact experiment. Component norms are not additive:
they do not sum to the norm of the total gradient.

The legacy height mask selects zero frames. The velocity mask selects 49.8% of
ankle-frame pairs. Mean selected ankle height is 12.3 cm versus 19.3 cm outside
the mask; inspected height/time plots place most selected points near stance
plateaus. These are joint-center heuristics, not measured sole contacts.
The audit retains current SI units and reductions explicitly; these are not an
exact implementation of the CAMDM loss scaling or paper-specified loss weights.

Audit report, exact windows, and contact plots are retained locally in
`runs/carc/inference_review/loss_audit/`. Repeat with:

```bash
python -m walk_like_that.evaluation.loss_audit \
  --checkpoint /path/to/epoch_0026.pt --data /path/to/100style.pkl \
  --output /path/to/audit --device cpu
```

## Evaluation and decision

Every epoch saves a checkpoint, the existing three-second preview, and the full
fixed benchmark: 24,576 denoising predictions and 96 ten-second rollouts. The new
`--eval-video` flag also renders and logs the ten-second validation comparison
to W&B under `evaluation/long_rollouts`, including looped references. Evaluate
all arms at the existing (+2,-1) attention bias. Keep raw per-style/time-resolved
metrics and positions, including wrist shape, pose errors at 1/3/10 seconds,
tracking, bone lengths, ankle contact fraction, and sliding proxy.

Primary comparisons are at the common epoch-29 endpoint against the concurrent
control. Per-epoch curves are diagnostics; selecting an earlier checkpoint is
exploratory and must be labeled as such. Total training loss is not comparable
across objectives.

Predeclared development gates:

- Reduced-velocity arm: seek >=10% lower held-out common-history pose-mean error,
  with neither held-out style worsening by more than 5%.
- Contact arm: seek >=15% lower held-out common-history sliding proxy, with no
  more than five percentage points lost in contact fraction and <=5% worse
  held-out pose-mean error.
- Either arm must keep held-out denoising MSE within 5% of control and
  position/yaw/bone-length errors within 10%. The velocity arm must also keep
  sliding within 10%. Check seen-style metrics and videos for distortion,
  stuck feet, and style regression before promotion.
- Report paired clip-bootstrap uncertainty for denoising, all rollout seeds,
  and per-style results. Passing a proxy threshold on two development styles is
  insufficient to claim broad unseen-style performance.

If a change passes, repeat the matched comparison with independent training seeds
before scaling training. If neither passes, retain the control objective and
investigate representation/style generalization or use the small known-style
memorization test. Do not automatically extend to epoch 100.

Submit `scripts/slurm/loss_ablation.slurm` from a fresh isolated source snapshot,
passing absolute data, copied checkpoint, and output paths. Dataset checksums are
enforced through the existing cluster evaluation manifest. The script uses the
existing W&B login and contains no credentials. Submission details and verified
source hashes are stored in `runs/carc/loss_ablation/jobs.json`.
