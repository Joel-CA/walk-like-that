# Joint100 history masking and effective loss audit

**No masking or loss-assembly defect was found in the audited paths.** The model uses the style encoder, particularly when history is unavailable, but accurate recent history substantially reduces its need to use the reference. Reconstruction and FK geometry dominate the measured gradients; equal loss coefficients do not imply equal influence. These observations support investigating pose-history reliance, not blindly extending training or replacing the paper's 15% mask probability.

Gallery: `runs/conditioning_audit_20261109/index.html`. [Numerical results and provenance](conditioning_audit_20261109.json). Previous finding: [pose-history component isolation](JOINT_HISTORY_COMPONENTS_20261109.md).

## What was checked against the actual training run

Final joint epoch100 / 1,875,400 updates, checkpoint SHA256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`. Read the final campaign's `source_hashes.json` from cluster and verified its SHA256 `44ff21a5ff0c397f4bac5eff9ff67d157ac276e808ea3cf442c6f50fa88c3045` against the campaign plan. Seven relevant local files match the recorded training hashes: trainer, dataset, diffusion model, style encoder, transformer modules, losses and config. This checks correspondence to the frozen source manifest; it does not rerun the historical optimizer.

The supplied paper PDF matches SHA256 `f942c640e63ada7adfac018dae58c3e546e528618a393848a16785a31d30d499`. Sources reviewed: paper §4.1 / Appendix A.1, pinned CAMDM loss code, [objective specification](OBJECTIVE_V1.md), and actual saved checkpoint configuration.

| Item | Actual behavior | Assessment |
| --- | --- | --- |
| History masking | Probability 0.15; one Bernoulli draw per example masks every past frame and feature, with the same draw applied to motion differences | Matches the stated probability and input-zeroing approach. Masking both streams together is our interpretation; the paper does not separately specify a difference-token dropout rule. |
| Projection behavior | Zeroing happens before the two linear projections; their learned biases and positional encodings remain | A masked input is not an absent token. No indication that this violates the paper's instruction to set past motion to zero. |
| Dropout / model settings | Dropout 0.2, 4 layers, 4 heads, dimension 256, FF 1024, GELU; eight diffusion steps; 10 past / 20 future frames at 30fps | Matches the listed humanoid defaults. Training explicitly calls `model.train()` each epoch. |
| Style sampling | Same source clip as content, separate 30–150-frame window, disjoint when possible; references padded with a padding mask | Consistent with dual-window sampling; disjoint preference is an implementation choice. Short clips may lack a disjoint window. Both datasets retain reference conditioning in this run. |
| Dataset mixture | Balanced 100STYLE / AMASS sampling, 0.5 ratio, epoch-random AMASS cycles | Frozen joint-training choice, not a verified paper mixing ratio. |
| Conditioning biases | Training calls use zero style/past attention biases; demo sampling uses +2 / −1 | The diagnostics below use the training biases. They are not measurements of live autoregressive inference. |
| Scaling / target | Scale buffer 1; clean-state reconstruction in physical-position / 6D-rotation representation | No hidden FPS multiplier reintroduced into the adapted temporal losses. |
| Objective | Reconstruction + velocity + geometry + consistency + foot, all coefficients 1 | Exactly `camdm_adapted_v1`, with validated objective provenance. It remains an adaptation, not verified author equations. |
| Gradient updates | Joint model and style encoder optimized together; global gradient norm clipped to 1 | No detach or missing style-encoder optimization path found. Per-term gradient norms below are before clipping. |

A fresh observation of **4,096 real training-path mask draws** yielded **611 masked examples (14.91699%)**. Both projection inputs were checked against the expected all-kept/all-zero tensors on every example. This is new executable evidence of the masking mechanism, not a log of historical masks. Boundary tests also verify that a draw of 0.15 is kept and 0.149 is masked.

The adapted loss computes the five weighted terms once; `rotation_velocity` and `fk_velocity` are subcomponents of `velocity`, not extra additions. Foot contacts are based on target FK ankle displacement <=1cm/frame, with all xyz entries and noncontact entries retained in the mean denominator. No legacy height-contact or FPS-squared velocity scaling was found in this checkpoint's objective.

## Paired held-out development probes

Selected **12 100STYLE development clips** (Aeroplane, Dinosaur, Neutral, Zombie plus eight deterministic filename-hash selections) and **10 AMASS development clips** (two from each of five development-probe collections). These are existing frozen holdouts, not unseen named 100STYLE categories. Local/cluster 100STYLE manifests differ only in pickle file checksum; all numerical-identity and split fields match. The local dataset and AMASS partition/cache identities validate against their manifests and checkpoint metadata. Each AMASS input archive was checksum-verified. Reference and content windows are disjoint.

For each clip, seeds 101/202 and all eight diffusion timesteps use the same noisy target and trajectory across four conditions: matched/swapped reference × history present/masked. Swapped references come from a different style for 100STYLE, or a different collection for AMASS; a different collection does not guarantee a different semantic style. No outputs are fed back into rollouts. This produces **1,408 denoising probes**.

At the noisiest step, t7:

| Dataset | Matched reference, history | Matched reference, masked history | Swapped reference, history | Swapped reference, masked history |
| --- | ---: | ---: | ---: | ---: |
| 100STYLE | 0.002432 | 0.006322 | 0.004201 | 0.051380 |
| AMASS | 0.008491 | 0.039623 | 0.010347 | 0.067923 |

Values are mean full-feature MSE across selected clips and both seeds. Masking history increases matched-reference error by **2.60× / 4.67×**. With history present, swapping the reference increases 100STYLE MSE by 0.001769; without history it increases MSE by 0.045058. This shows that the reference matters and that its influence is much more apparent without recent motion. It does not imply that swapped-reference predictions ought to reconstruct the original target: a correctly used different style can intentionally increase that error.

The lowest-noise input already contains substantial target information, so lower error and weaker conditioning sensitivity there are expected. These curves cannot establish the quality of free generation or interpolated-style rollouts.

## Effective loss balance

Across all eight timesteps and both seeds, with matched references and history present:

| Weighted loss component | 100STYLE | AMASS |
| --- | ---: | ---: |
| Reconstruction | 0.002146 | 0.005561 |
| Velocity | 0.000295 | 0.000254 |
| Geometry | 0.000299 | 0.002870 |
| Consistency | 0.000120 | 0.000626 |
| Foot | 0.00000496 | 0.00000718 |
| Total | 0.002865 | 0.009318 |

Reference contact occupancy is **53.1% / 57.6%**; foot supervision is active, although its magnitude is small. Term magnitudes alone are not a basis for raising weights: their derivative scales and intended roles differ.

Measured each weighted term's parameter gradient separately, plus the actual summed objective gradient, on all 22 clips at t0/t7, seed101, with matched references and both history conditions: **528 gradient rows**. Dropout was disabled for deterministic pairing; these are fresh checkpoint sensitivities, not historical training gradients or Adam update sizes. The probes retain graph connectivity through the style encoder.

Mean total-parameter gradient norms at t7 with history present:

| Component | 100STYLE | AMASS |
| --- | ---: | ---: |
| Reconstruction | 0.05315 | 0.14043 |
| Velocity | 0.00317 | 0.00439 |
| Geometry | 0.04203 | 0.20625 |
| Consistency | 0.02672 | 0.08153 |
| Foot | 0.00044 | 0.00069 |
| Combined objective | 0.07864 | 0.32136 |

**Gradient norms do not add**: directions may reinforce or cancel. Reconstruction and geometry dominate these measurements, while foot and velocity have smaller norms. There is no evidence here for the old legacy velocity-loss domination.

The combined objective's style-encoder gradient norm increases when history is masked:

| Dataset | Present: mean / median | Masked: mean / median |
| --- | ---: | ---: |
| 100STYLE | 0.00495 / 0.00298 | 0.02284 / 0.01921 |
| AMASS | 0.07969 / 0.01529 | 1.73976 / 0.21802 |

The masked AMASS mean is strongly skewed: **CMU/43/43_03_poses.npz** has style-gradient norm **15.64**, about 90% of the summed per-clip norms. Do not generalize that mean into a claim that AMASS always dominates training; batch averaging, gradient directions, dropout, clipping and optimizer state matter. This outlier deserves targeted inspection before changing the objective or masking rate.

Applying the 85/15 history mixture to these deterministic matched-reference loss estimates gives masked examples about **25.3% of expected 100STYLE loss / 30.3% of expected AMASS loss**, despite being 15% of samples. These are subset-based scalar estimates, not shares of historical gradients or learning. They argue against assuming that masked examples provide negligible supervision merely because masking is infrequent.

## Interpretation and next recommendation

The strongest current explanation is **learned reliance on consistent recent poses, amplified by autoregressive feedback**. During training, history and reference both come from the same real clip; during a blend or style change, generated history can remain endpoint-like while the latent asks for something else. The paper uses the same broad reconstruction/dual-sampling idea, so this explanation is not itself evidence of an implementation discrepancy or a reason to claim the authors' results are unattainable.

No verified mask/weight bug warrants a production fix. Preserve the paper-aligned 15% baseline and existing checkpoint. There is no direct interpolation-linearity objective in this implementation, and unit-length latents plus SLERP do not guarantee a linear pose response; the paper does not state such a linearity constraint either.

**Next bounded experiment:** reduce attention to **pose-history tokens only**, keeping motion-difference attention unchanged, as a separate diagnostic. Compare baseline pose/difference biases −1/−1 with pose −1.5 and −2 (difference −1), fixed style bias +2, paired seeds/references/noise and identical commands. Include additional style pairs and measure command tracking, boundary continuity and foot motion alongside blending. Gate any longer experiment or default change on those checks; earlier uniform past-attention weakening damaged continuity/steering proxies.

Before proposing a training ablation, inspect the CMU masked-gradient outlier and reproduce the relevant gradient measurements in training mode with controlled dropout on training-only clips. Increasing masking or reweighting losses would be a separately labeled research ablation, not a repair that makes the baseline automatically closer to the paper. No retraining is recommended solely from this audit.

## Validation and artifacts

- 25 focused tests: mask probability boundary, shared projection masking, forced masking, RNG/mode/hook cleanup, analytic weighted-gradient norms, adapted/legacy loss contracts, history component checks and cross-dataset integration.
- All 1,408 probe rows are unique and finite; every weighted objective sum checks. All 528 gradient rows are finite. Input/source provenance validates.
- `probes.csv`, `gradients.csv`, `summary.json`, `analysis.json`, `source_verification.json`, `training_source_hashes.json`, `manifest.json`, `validation.json` and `conditioning.png` are in the gallery directory.
- An initial run with gradients on only two clips is preserved under `runs/conditioning_audit_20261109_pilot/`; conclusions above use the expanded final run.
- No training job, production model edit, model-weight update or demo-default change was made.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
.envs/walk-like-that/bin/python -m walk_like_that.evaluation.conditioning_audit \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --data data/100style.pkl \
  --style-protocol experiments/reproduction/diffusion_all100_local.json \
  --training-protocol experiments/reproduction/diffusion_all100_carc.json \
  --cache runs/style_only_vs_joint_20261103/cache \
  --amass-protocol runs/style_only_vs_joint_20261103/amass_protocol.json \
  --output runs/new_conditioning_audit
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/walk-mpl \
.envs/walk-like-that/bin/python scripts/diagnostics/conditioning_audit_report.py runs/new_conditioning_audit
```
