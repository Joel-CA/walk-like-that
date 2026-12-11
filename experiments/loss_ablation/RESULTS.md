# Loss-ablation review — 2026-10-20

The reduced-velocity objective is the strongest follow-up candidate, but neither
alternative passes all predeclared epoch-29 promotion gates. Keep the existing
baseline/defaults. Replicate the reduced-velocity comparison and diagnose its
remaining pose/tracking errors before extending training or starting over.

## Completion and comparison validity

| Slurm task | Arm | Runtime | W&B |
| --- | --- | --- | --- |
| 13244528_0 | Control | 2:05:45 | [147e6dud](https://wandb.ai/<wandb-entity>/walk-like-that/runs/147e6dud) |
| 13244528_1 | Velocity weight 0.03 | 2:01:32 | [80gc3jlg](https://wandb.ai/<wandb-entity>/walk-like-that/runs/80gc3jlg) |
| 13244528_2 | Velocity contact, weight 0.01 | 2:03:24 | [9v9g98rs](https://wandb.ai/<wandb-entity>/walk-like-that/runs/9v9g98rs) |

All tasks completed with exit code 0, and all W&B runs finished. Each GPU job
passed 13 startup tests. All trained epochs 27–29 with 392,947 samples per epoch;
steps were 331,560, 343,840, and 356,120: exactly 36,840 updates after epoch 26.
These were full training runs, not short smoke tests.

All nine evaluation reports contain 24,576 denoising predictions, 48 clip scores,
and 96 complete rollouts. Manifests and rollout identities match; metrics and raw
denoising errors are finite. Inference remained at (+2, -1). W&B configurations
confirm the intended objective changes, learning rate 3e-5, same source checkpoint,
and same evaluation-manifest hash. Each W&B run contains all three long validation
videos plus three short previews.

Primary results below compare the common epoch-29 endpoint, not independently
selected best checkpoints. Rollout metrics use common Neutral history, both
reference windows, three noise seeds and straight/turning commands. Pose error is
a reference-relative pose-mean statistic; it is not a style classifier score.
Position error is mean root tracking error over ten simulated seconds, not final
displacement.

## Endpoint results

Lower is better except for contact fraction, whose interpretation requires care.

| Metric | Control | Velocity 0.03 | Contact 0.01 |
| --- | ---: | ---: | ---: |
| Held-out denoising MSE | 0.007308 | **0.006665 (-8.80%)** | 0.007383 (+1.03%) |
| Held-out pose error, cm | 6.096 | **5.745 (-5.76%)** | 6.162 (+1.08%) |
| Held-out wrist-span error, cm | 22.886 | **12.565 (-45.10%)** | 23.431 (+2.38%) |
| Position error, cm | 2.505 | **2.086 (-16.71%)** | 2.941 (+17.43%) |
| Yaw error, rad | 0.013231 | 0.013565 (+2.52%) | 0.014557 (+10.02%) |
| Bone-length error, cm | 1.338 | **1.012 (-24.35%)** | 1.391 (+3.96%) |
| Ankle sliding proxy, m/s | 0.3374 | 0.3480 (+3.12%) | **0.2757 (-18.30%)** |
| Ankle contact fraction | 54.90% | 55.41% | 54.35% |
| Seen-style denoising MSE | 0.002083 | **0.001803 (-13.45%)** | 0.002133 (+2.36%) |

The velocity arm passes the declared held-out denoising, tracking, bone-length,
sliding and per-style non-regression checks, but its 5.76% pose improvement misses
the required 10%. It is an exploratory candidate, not a gate-passing replacement.

The contact arm meets the 15% sliding-improvement target without materially losing
contact (a 0.55 percentage-point drop). It fails the position-error guardrail,
and narrowly fails the 10% yaw guardrail. The position regression is 0.44 cm in
absolute terms; the rejection follows the predeclared relative guardrail, not a
claim that this small absolute change is catastrophic. It also leaves style
matching essentially unchanged. Do not combine these loss changes yet.

## What improved, and what remains wrong

| Style | Reference wrist span, m | Control | Velocity 0.03 | Contact 0.01 |
| --- | ---: | ---: | ---: | ---: |
| Aeroplane | 1.325 | 0.984 | **1.158** | 0.974 |
| Dinosaur | 0.309 | 0.426 | **0.394** | 0.427 |
| Neutral | 0.513 | 0.515 | 0.514 | 0.514 |
| Zombie | 0.623 | 0.616 | 0.623 | 0.615 |

The reduced-velocity result is more than a smaller weighted training total.
Aeroplane pose error improves 4.72%, Dinosaur 7.42%, Neutral 8.18%, and Zombie
25.98%. Held-out denoising improves for both styles: Aeroplane 0.006033 -> 0.005308;
Dinosaur 0.008583 -> 0.008023. Arm extension is substantially less attenuated,
but matching wrist span alone does not establish correct arm direction, gait, or
whole-body style. Aeroplane wrist-forward error actually increases modestly.
The much smaller whole-pose gain is therefore meaningful.

Inspected epoch-29 video frames at approximately simulated seconds 1, 5 and 9
still show generated/reference pose differences. This inspection does not certify
foot contacts or temporal smoothness. The 1/3/10-second pose metrics retain the
reduced-velocity improvement; it is not limited to the initial frames.

There are also seen-style control tradeoffs hidden by held-out averages:
reduced velocity increases Neutral tracking error from 1.74 to 2.04 cm (+17%).
Mean seen-style yaw error rises from 0.0212 to 0.0279 rad (+31.6%, approximately
0.38 degrees of additional error). Aeroplane yaw increases 10.35% while Dinosaur
yaw improves. These warrant explicit per-style checks in the follow-up.

The existing rollout benchmark uses two windows from each style's **forward-walk
clip**, not two independent clips. Broader reference/action evaluation is needed
before generalizing these improvements to the whole style.

## Curves and uncertainty

| Arm | Held-out MSE, epoch 27 | Epoch 28 | Epoch 29 |
| --- | ---: | ---: | ---: |
| Control | 0.007454 | 0.007072 | 0.007308 |
| Velocity 0.03 | 0.006822 | 0.006523 | 0.006665 |
| Contact 0.01 | 0.007565 | 0.007181 | 0.007383 |

All three training epoch-mean totals decrease. Reduced velocity's raw reconstruction
MSE falls 0.002991 -> 0.002910 -> 0.002874, while its raw velocity error rises
0.04439 -> 0.04580 -> 0.04615. This is an observable objective tradeoff, not evidence
of stopped training. Its lower total loss partly follows mechanically from changing
the coefficient, so totals must not be compared between arms.

Reduced velocity beats control on held-out denoising at every matched epoch.
All three arms have an epoch-28 denoising dip and epoch-29 rebound, despite decreasing
training totals. That is compatible with validation fluctuation under shared
training randomness; three epochs do not establish a long-term convergence trend.
Epoch 28 is best for denoising, whereas epoch 29 is best for reduced-velocity pose
error. Choosing the former after inspection would be exploratory.

Paired, style-stratified clip-bootstrap 95% intervals for epoch-29 denoising
MSE difference versus control (2,000 resamples):

- Velocity 0.03: **[-0.0007414, -0.0005483]**.
- Contact 0.01: **[+0.0000540, +0.0000963]**.

All three evaluation noise seeds show the same denoising direction:

| Noise seed | Control MSE | Velocity 0.03 | Contact 0.01 |
| --- | ---: | ---: | ---: |
| 101 | 0.007279 | 0.006639 | 0.007353 |
| 202 | 0.007306 | 0.006666 | 0.007383 |
| 303 | 0.007339 | 0.006690 | 0.007414 |

Reduced-velocity pose error improves at each rollout noise seed as well. Complete
per-seed, per-style, per-reference and per-command results are in `comparison.json`.
These are evaluation-noise repeats of **one training fork**, not independent
training runs. Bootstrap intervals describe evaluation-clip uncertainty within
two repeatedly used development styles. They do not establish general unseen-style
performance or training-seed robustness.

## Recommended next work

1. **Replicate control vs velocity 0.03 with two additional continuation seeds.**
   Four jobs, each three epochs from the same epoch-26 model and Adam state at
   3e-5, through epoch 29. Pair each control/candidate with identical new training
   randomness. Keep all other losses, inference biases and the full validation
   protocol fixed. Based on these measured runtimes, budget about 8.2 GPU-hours
   total, three hours per task, at most two concurrent GPUs. Report all three
   paired comparisons including this original one. Keep the 10% pose gate;
   do not keep rerunning until one seed passes.

   This is justified as an exploratory replication by the denoising, arm-shape,
   and geometry gains despite failing the whole-pose threshold. It is not a
   promotion or retroactive relaxation of the original rule.

   The trainer currently restores checkpoint RNG state and forbids changing
   `config.seed` on forks. Merely changing a YAML seed will not create these
   repeats. Add and test an explicit fork-only RNG override that reseeds Python,
   NumPy, Torch CPU and CUDA after restoring weights/Adam; log it separately.
   This tests stochastic fine-tuning robustness, not independent pretraining.

2. **Diagnose the remaining style/control gap on the existing control and
   velocity-0.03 epoch-29 checkpoints.** Reuse the reference-diagnostic cases
   (single block versus rollout, same-clip versus cross-clip references,
   native versus commanded trajectories). Add upper-/lower-body and directional
   arm-error breakdowns, and examine Neutral/Aeroplane heading/tracking.
   Check forward/backward/sideways reference motions and turning, keeping each
   comparison paired. This distinguishes better arm width from broader style
   fidelity and checks whether seen-style control degradation persists.

3. **Defer a full restart, epoch-100 continuation, and combined-loss experiments.**
   If replication preserves the gains and diagnostics explain the remaining
   errors, predeclare a short matched extension of control and velocity 0.03.
   If the gains do not replicate, retain the control and investigate the
   representation/conditioning with a bounded known-style memorization test.
   Revisit contact weighting separately after the style/tracking tradeoff is
   understood. Use genuinely untouched styles in any future from-scratch test
   split; Aeroplane and Dinosaur are now development validation.

This review submits no new jobs and changes no training/inference defaults.

## Reproduction and artifacts

`analyze.py` validates report completeness/compatibility and reproduces
`comparison.json`, `epoch_curves.png`, and sampled video-frame sheets:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl \
  python experiments/loss_ablation/analyze.py \
  --review runs/carc/loss_ablation/review
```

The ignored review directory contains all nine reports, raw denoising rows and
rollout arrays, per-epoch GIFs, Slurm logs, W&B configuration/summary snapshots,
epoch histories and video listings. Report SHA256 hashes are in `comparison.json`.
The remote root is recorded in `runs/carc/loss_ablation/jobs.json`.

The GIFs contain 150 frames representing ten simulated seconds. Their encoded
frame delays are 60 ms, so playback lasts nine seconds. This rendering-time
rounding does not change evaluation durations or metrics; correct it before
using playback speed to judge gait timing.
