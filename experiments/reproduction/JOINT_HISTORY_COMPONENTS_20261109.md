# Joint epoch100: pose-history versus motion-difference conditioning

**The pose-history pathway dominates the late wrist-spacing response in these Aeroplane/Dinosaur tests.** Independent motion-difference substitutions have comparatively small effects on that measurement. This narrows the previous history-feedback finding to a conditioning pathway; it does not prove memorization or identify a training defect.

Gallery: `runs/joint_history_components_20261109/index.html` (six GIFs and response curves). [Machine-readable summary](joint_history_components_20261109.json). Preceding experiment: [joint blend debug](JOINT_BLEND_DEBUG_20261109.md).

## Controlled experiment

Final joint epoch100 checkpoint SHA256: `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`. Uses the already captured correction-on rollouts; no new autoregressive outputs are fed back. Three reference pairs (FW/SW/TR1), seeds 2026–2028, seven complete calls from 0 to 3.4 seconds. Inference retains +2 style / −1 past attention and the captured command trajectory, central latent and full diffusion RNG stream.

For each captured call, independently choose pose-history tokens and motion-difference tokens from two donors:

| Combination | Pose history | Motion differences |
| --- | --- | --- |
| AA | A | A |
| BA | B | A |
| AB | A | B |
| BB | B | B |

A/B denote donor histories, not the latent supplied to the prediction. Near-switch donors are 55/65% Dinosaur with a fixed 60% latent for FW, and 60/70% donors with a fixed 65% latent for SW/TR1. The strong-Dinosaur check uses 55/85% donors with a fixed 80% latent for all three references. A temporary hook replaces only the difference projection input; pose inputs are asserted unchanged at all eight denoising steps. No production inference code or defaults changed.

## Results

Signed changes in **centimeters of mean predicted wrist spacing**, at the captured 3.4-second call, averaged across three seeds and 20 predicted frames. Negative means narrower arms.

| Reference / Dinosaur latent | Total history contrast | Pose contribution | Difference contribution | Interaction |
| --- | ---: | ---: | ---: | ---: |
| FW / 60% | -92.68 | -92.63 | -0.04 | 0.17 |
| FW / 80% | -32.76 | -34.20 | 1.44 | -2.35 |
| SW / 65% | -93.72 | -93.76 | 0.04 | -1.29 |
| SW / 80% | -46.74 | -46.45 | -0.29 | 0.20 |
| TR1 / 65% | -93.74 | -93.70 | -0.04 | -0.83 |
| TR1 / 80% | -51.71 | -50.64 | -1.06 | 1.29 |

Pose contribution = ((BA−AA)+(BB−AB))/2. Difference contribution = ((AB−AA)+(BB−BA))/2. Their sum is BB−AA. Interaction = BB−BA−AB+AA; it is not an additional additive contribution. These are factorial conditional contrasts, not fractions of attention or explained error.

At the switch, the pose contribution is about −93cm while the averaged difference contribution is under 0.05cm in magnitude. At 80% Dinosaur, pose contributions remain −34 to −51cm; difference contributions are −1.06 to +1.44cm. Earlier calls can show larger difference contributions, so the late result should not be generalized to every phase.

For the FW switch example, all predictions receive the **same 60% Dinosaur latent**. Averaged wrist spacing is 1.314m for AA, 1.312m for AB, 0.386m for BA and 0.387m for BB. Switching the pose-history row changes the outcome substantially; switching the difference column barely changes this particular measurement.

The other recorded posture measurements broadly support pose-history dominance, but motion differences are not irrelevant: their late knee-flexion contribution ranges from −3.06 to +1.95 degrees across these six conditions. Full values and seed ranges are in the JSON/CSV artifacts.

## Visual interpretation and limitations

Each GIF has pose donor A/B in rows and difference donor A/B in columns. All four cells use identical latent/noise/trajectory. A GIF repeats **one 20-frame prediction**, displayed at 15fps after subsampling; it is not a continuously running modified policy. The table averages three seeds; the GIF shows seed2026 only.

Pose history is a ten-frame sequence and already encodes movement, not just static posture. Crossing pose and difference donors can create inconsistent, out-of-distribution conditioning. Therefore these experiments identify sensitivity of the existing model; they do not establish that removing differences or weakening pose history would improve a live policy. Three reference pairs from one style pair are not general evidence across all styles. No paper-comparative or physics-quality score is claimed.

## Recommended next steps

1. Audit the **effective training history masking and weighted loss contributions**, including the actual checkpoint configuration, training inputs and dropout behavior, against the frozen paper adaptation. Distinguish a verified bug from a plausible learned shortcut. Record history-present versus history-masked behavior on held-out development clips with paired noise.
2. Only after that audit, design a separate pose-specific conditioning ablation if warranted. Keep the baseline and motion-difference pathway as controls; measure blending across additional style pairs plus steering, boundary continuity and foot-motion proxies. The earlier uniform history-attention reduction degraded some of these measures.
3. Do not extend unchanged training or replace demo defaults based on these one-call interventions alone.

## Validation and reproduction

Six focused tests passed, covering projection isolation/scaling, consistent-input equality, exception cleanup, factorial arithmetic, transparent replay and attention inference. All **504 predictions**, **126 finite NPZ archives**, **378 exact replay controls**, and **six ten-frame GIFs** validated; local gallery links resolve. Every original-history replay and both consistent-donor branches reproduce the original sampler exactly. All eight denoising calls receive the intended intervention; hooks are removed afterward. Checkpoint/source/capture hashes and input archive hashes are recorded in `manifest.json`; artifact checks are in `validation.json`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl PYTHONPATH=. \
.envs/walk-like-that/bin/python -m walk_like_that.evaluation.style_history_components \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --captured runs/joint_history_replay_20261109 \
  --output runs/new_joint_history_components
```

No training job, model-weight change, baseline/default change or remote experiment was performed.
