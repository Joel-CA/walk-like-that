# Overfit diagnostic review — October 22, 2026

**Both jobs completed and passed every predeclared denoising criterion.** The
representation, denoiser and sampler can reproduce these known motions closely
with the existing full loss. The clearest remaining effect in this experiment
is the inference attention bias: (+2,-1) worsens reproduction after memorization,
while trajectory correction largely removes accumulated root drift.

This is a successful small-set sanity check, not evidence of unseen-style
quality. Keep production defaults and checkpoints unchanged. First test whether
the inference effect transfers to full-data checkpoints and unmemorized windows;
then decide on the conditional velocity-0.05 training experiment.

## Completion and integrity

| Job | Objective | Runtime | Finished, PDT October 21 | W&B |
| --- | --- | --- | --- | --- |
| 13290742_0 | Full loss | 11:25 | 15:18:49 | [3ebvl80a](https://wandb.ai/<wandb-entity>/walk-like-that/runs/3ebvl80a) |
| 13290742_1 | Reconstruction only | 10:07 | 16:54:10 | [0h14tusj](https://wandb.ai/<wandb-entity>/walk-like-that/runs/0h14tusj) |

Both have Slurm COMPLETED / exit 0:0, finished W&B state, exactly 2,000 training
updates, and **17 passed startup tests**, including CUDA. Short runtimes are
expected for this bounded experiment; neither job stopped early. The user queue
was empty at verification.

Validated all eight evaluation reports (updates 0/500/1000/2000 for both arms),
each containing 2,320 denoising predictions, 12 sampled blocks and 24 ten-second
rollouts. All record identities match, metrics are finite, summaries and gates
recompute correctly, and initial metrics match between arms within 1e-7. Input,
protocol and training-schedule hashes agree. All 288 raw NPZ evaluations are
finite with correct shapes, and all 16 GIFs have the expected frame counts.
W&B contains eight videos per run, including the final checkpoint videos.

Reports, raw evaluations, videos and logs are downloaded under
`runs/carc/overfit_sanity/review/`; archive SHA256 is
`a8e05fbd3055260269fb0580b32507720e657b977e74f2c09d562ddaf01ba96e`.
Model checkpoints remain on cluster. The earlier source-motion audit found less
than one micrometre maximum position discrepancy; this review found no reason
to change that reconstruction path.

## The full loss can learn the target

Fresh-noise results at the fixed 2,000-update endpoint:

| Objective | Style | Mean denoising MSE reduction | Highest-noise mean joint error |
| --- | --- | ---: | ---: |
| Full | Neutral | 97.58% | 2.17 mm |
| Full | Zombie | 98.72% | 2.22 mm |
| Reconstruction only | Neutral | 98.05% | 2.62 mm |
| Reconstruction only | Zombie | 98.94% | 2.60 mm |

The required reduction was 80%, and the highest-noise joint-error limit was
20 mm, separately for both styles. Training-bank noise passes as well. The
improvement persists at all three fresh noise seeds. Their aggregate final/initial
MSE ratios are approximately 0.01785 for full loss and 0.01454 for reconstruction.
These are noise repeats on fixed targets, not independent training seeds.

Fresh MSE decreases at every saved checkpoint. At update 500, full-loss
highest-noise joint errors are already 5.17/4.76 mm (Neutral/Zombie), decreasing
to 3.31/3.26 mm at update 1,000 and 2.17/2.22 mm at update 2,000. This is clear
optimization progress, not a misleading low loss caused by averaging alone.

Reconstruction-only achieves lower feature MSE, but it does not consistently
beat the full objective on joint accuracy or rollouts. Removing the auxiliary
losses is therefore unnecessary for memorization and is not justified as a
production change by this experiment. Full loss may still trade off style and
motion dynamics at full dataset scale; this test does not disprove that.

## Full sampling also succeeds; attention biases perturb the solution

Mean Euclidean joint error in the first sampled 20-frame block, averaged over
three fresh noise seeds (centimetres):

| Objective | Style | Biases (0,0) | Biases (+2,-1) |
| --- | --- | ---: | ---: |
| Full | Neutral | 0.320 | 2.544 |
| Full | Zombie | 0.223 | 1.294 |
| Reconstruction only | Neutral | 0.292 | 2.824 |
| Reconstruction only | Zombie | 0.281 | 1.413 |

The (0,0) setting removes additive attention biases; it **does not remove style
conditioning**. Style and history tokens remain. Sampling with training-time
biases can closely reproduce the target, so there is no demonstrated basic
sampler failure on this set. The (+2,-1) perturbation worsens sampled-block
accuracy by roughly 5–10 times after memorization in both arms.

This effect is not explained by inference noise: for full-loss Neutral, the
three unbiased block errors are 0.322/0.318/0.320 cm versus guided
2.541/2.546/2.544 cm. Zombie shows the same consistent direction.

## Correction removes root drift, not the bias-induced pose discrepancy

Ten-second, frame-aligned rollout joint errors at update 2,000 (centimetres):

| Objective | Style | (0,0), correction off | (0,0), correction on | (+2,-1), correction off | (+2,-1), correction on |
| --- | --- | ---: | ---: | ---: | ---: |
| Full | Neutral | 4.815 | **0.330** | 12.524 | 2.782 |
| Full | Zombie | 6.569 | **0.470** | 12.907 | 4.257 |
| Reconstruction only | Neutral | 2.089 | **0.452** | 12.091 | 3.585 |
| Reconstruction only | Zombie | 1.418 | **0.397** | 16.715 | 4.206 |

Without correction, unbiased full-loss rollouts have root errors of 4.78/6.16 cm
but body-relative joint errors of only 0.285/0.328 cm. Their final one-second
joint errors grow to 7.41/14.15 cm. With correction, body-relative errors remain
similar (0.287/0.339 cm), while root errors fall to 0.174/0.326 cm and final-second
joint errors to 0.464/0.605 cm. The main accumulation here is global tracking.

Under (+2,-1) with correction, full-loss body-relative errors are 2.60/4.24 cm.
Consequently, remaining error cannot be attributed only to root drift: the
attention perturbation also changes pose. Reconstruction-only has the same
pattern. Keep correction enabled for subsequent controlled comparisons.

Reviewed final block frames and sampled rollout frames agree with close
unbiased target reproduction and remaining guided pose differences. The viewer
recentres each character in xy, so apparent visual alignment hides global drift;
the world/root metrics above are necessary. Static frame inspection does not
certify temporal smoothness or physical contacts.

## Limits and reconciliation with earlier experiments

- Only two seen-style target segments were memorized, using 58 overlapping
  contexts, no dropout/history masking, fixed training noise and fresh Adam.
  Good fresh-noise performance is not new-motion or new-style generalization.
- Matched histories can identify the target sequence. This success does not
  establish that style references are necessary, correctly disentangled, or
  faithful to the complete paper method. The earlier reference-swap diagnostics
  demonstrate style sensitivity in the broader models, a different claim.
- Only the first context of each segment was sampled as a standalone block.
  Denoising spans all 58 contexts and rollout spans all 300 target frames.
- Exact-target errors include phase differences in stochastic generation. They
  are appropriate memorization probes, not general style-quality scores.
- Both full and reconstruction-only checkpoints are diagnostic artifacts and
  should not replace the full-data model in normal inference.

The inference result does **not** overturn the earlier 12-setting sweeps at
epochs 26/28, where no setting passed the production improvement gates. At update
0 here, Zombie's corrected rollout error is actually slightly lower with
(+2,-1): 6.922 versus 7.028 cm. The large unbiased advantage appears after this
specialized fine-tuning. Do not extrapolate it into an immediate global switch
to (0,0), or claim guidance explains the original held-out-style failure.

## Next recommendations

1. **Do a targeted inference-only transfer check before more training.** Evaluate
   the existing full-data epoch-29 control and velocity-0.03 checkpoints at the
   four settings (0,0), (+2,0), (0,-1), (+2,-1), keeping correction enabled. The
   intermediate settings distinguish style amplification from history suppression.
   Reuse the fixed full benchmark and noise seeds, but supplement its pose-mean
   statistics with native/matched exact-target block errors on additional
   Neutral/Zombie windows outside this tiny target/reference set. Include
   common-history and wrong-reference controls separately; they must not be
   scored as phase-aligned memorization targets. Report Aeroplane/Dinosaur
   reference-relative style and control metrics as before.

   Run the same four-setting block probe on the two diagnostic checkpoints for
   the memorized and additional windows. This tests whether the effect is specific
   to memorization and whether the reference remains useful when history is less
   informative. Reuse previous epoch-26/28 results for context instead of
   repeating their full twelve-setting sweeps. This needs evaluation, not another
   training run. A reasonable initial batch is two production-checkpoint tasks
   plus one task for the smaller diagnostic-checkpoint probes, at most two GPUs.

2. **Keep the velocity-0.05 comparison as the next bounded training hypothesis.**
   The prerequisite capability check has passed. After the inference check fixes
   a fair evaluation setting, compare 0.05 from epoch 26 through epoch 29 with
   seeds 2027/2028. Existing 0.1/0.03 controls are reusable only under the same
   training/data protocol; reevaluate every arm if the inference setting changes.
   Retain the predeclared >=10% pose gain and per-style/control/sliding guardrails.
   If no inference setting qualifies on production checkpoints, keep (+2,-1)
   for this comparison rather than tuning the setting to favor one objective.

3. **Do not remove auxiliary losses, restart from scratch, or launch an
   epoch-100 continuation on this evidence.** The model can fit known motion with
   its full objective, and the sampler/corrector can preserve it. The unresolved
   question is full-data style generalization and the interaction with inference
   biases, not inability to optimize this representation. The narrow checks above
   should determine whether an extended paired training run is warranted.

No new jobs were submitted and no production defaults changed during this review.

## Reproduce this analysis

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl \
  python experiments/overfit_sanity/analyze.py \
  --review runs/carc/overfit_sanity/review
```

`comparison.json` contains all checkpoint metrics, recomputed gates, training
curves and report hashes. `comparison.png` separates denoising, world rollout
error and body-relative rollout error. The ignored review directory also holds
W&B completion/video listings, scheduler accounting and sampled video frames.
