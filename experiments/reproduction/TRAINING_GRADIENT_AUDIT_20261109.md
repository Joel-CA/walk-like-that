# Training-mode gradient and CMU outlier audit

Completed 2026-11-10; artifact paths retain the experiment’s 20261109 identifier.

**No numerical-gradient defect was found.** The large CMU evaluation-mode gradient reproduces, but drops substantially with training dropout, mainly when dropout is enabled in the style encoder. The flagged clip is a development holdout: it was not part of this run's optimizer training. Separate training-only probes show a consistent increase in style-encoder gradients when history is masked, without reproducing the extreme 15.64 gradient norm.

Gallery: `runs/training_gradient_audit_20261109/index.html` (plots, reference GIF and denoising comparison). [Numerical evidence](training_gradient_audit_20261109.json). This follows the [conditioning audit](CONDITIONING_AUDIT_20261109.md) and the [unsuccessful pose-attention intervention](POSE_ATTENTION_ABLATION_20261109.md).

## Protocol and data provenance

Final joint epoch100 checkpoint SHA256 `3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47`. Same frozen 100STYLE and AMASS partitions as training; all checkpoint/partition identity checks retained. Twelve AMASS training-cache files were downloaded read-only from the final cluster campaign input directory and checked against the frozen cache manifest. Two clips per collection were selected by filename hash, independently of observed gradients, from BMLmovi, BioMotionLab_NTroje, CMU, KIT, MPI_HDM05 and Transitions_mocap.

Training-only comparison: **12 100STYLE clips** (one each from Aeroplane, Dinosaur, Neutral, Zombie and eight hash-selected styles) and **12 AMASS clips**. Each reference uses the first 150 frames, with the following 30 frames supplying history/target; references/content are disjoint. Clip selection is deliberately small and stratified, not an estimate of the window-weighted training distribution.

The separately reported development outlier is `CMU/43/43_03_poses.npz`, cached as `008a8a909e9b95a1f24ed429fcd909e2dfd41446639fe0e5f01e7400060be525.npz`. Its partition membership and checksum were verified. **No development gradient is used for an optimizer update.** `model.train()` here enables dropout, not optimization.

For all 25 clips:

- Evaluation mode: noise seed101, timesteps0/7, history present/masked.
- Training mode: noise seeds101/202 × dropout seeds701/702/703 × timesteps0/7 × history present/masked.
- Training attention biases remain zero. Keep/drop is forced through the existing mask path by temporarily setting its probability to 0 or 1; the same mask RNG draw is still consumed. Probability 0.15 and all module modes are restored afterward.
- Each paired training-mode prediction uses identical noisy input and dropout seed. All 300 pairs finish with identical RNG states. Tests additionally observe matching explicit dropout masks and verify keep/drop inputs.
- Compute all five weighted component gradients and the combined-objective gradient separately, without clipping, backward accumulation or an optimizer step. Model state is checked exactly unchanged at completion; parameter `.grad` fields remain unset.

Totals: **700 prediction probes, 4,200 gradient rows and 300 training-mode pairs**. Per-example gradient norms are not batch-gradient norms, Adam update sizes or estimates of historical loss contributions. No population significance or training-instability claim follows from these small samples.

## CMU result: difficult prediction, strong mode dependence

At t7 with history masked, the previous evaluation result reproduces: total loss **0.428759**, style-encoder gradient norm **15.640577**. All six prior component/total records match within the declared numeric tolerance. Under training dropout, across two noise seeds and three dropout seeds:

| Measurement | Evaluation mode | Training mode: mean (range) |
| --- | ---: | ---: |
| Total loss | 0.428759 | 0.329894 (0.296759–0.355989) |
| Style-encoder gradient norm | 15.640577 | 0.900860 (0.489303–1.444823) |
| Total-parameter gradient norm | 16.57147 | 2.37166 |

The held-out target contains a strongly tilted pose, while the high-noise, history-masked prediction remains more upright. The gallery distinguishes the predicted explicit positions from positions reconstructed by FK. This illustrates a difficult reference-to-target denoising case, not an autoregressive rollout or proof that the source data is corrupt.

### Numerical explanations checked

- Cached source quaternion norm error is at most **5.96e-8**. For all 25 encoded targets, FK/explicit-position disagreement is at most **5.96e-7m**, and the minimum rotation perpendicular-vector norm is approximately1. These are representation consistency checks; because targets are constructed through FK, they do not independently prove the original retargeting matches the real motion.
- The outlier's predicted 6D rotation vectors are not close to the normalization singularity: evaluation masked minimum first-vector norm **0.675**, minimum perpendicular-vector norm **0.802**. In the six matched training-mode t7 masked probes, the minimum perpendicular norm remains at least approximately **0.718**.
- Recomputing the same geometric objective/output gradient in float64 gives a relative gradient difference of **1.29e-7** versus float32. Geometry loss is 0.229237810 versus0.229237799. This does not suggest a floating-point error causing the large gradient.
- A central finite difference along the unit-latent tangent direction matches autograd: analytic derivative **1.525195**, numerical **1.525164** at epsilon0.001 (relative error **2.07e-5**). Epsilon0.01/0.0001 also agree within about0.06%. This is a directional consistency check, not a complete gradient proof.
- The unnormalized style register has norm **7.57** in evaluation mode; unit-latent normalization is not dividing by a nearly zero vector.

### Encoder versus decoder dropout

On the same masked CMU target/noise, style-encoder and motion-decoder modes were crossed. Encoder and decoder RNG streams were seeded separately so changing encoder dropout consumption could not shift decoder masks. Means over three dropout seeds:

| Style encoder | Motion decoder | Style-encoder parameter-gradient norm |
| --- | --- | ---: |
| Eval | Eval | 15.6406 |
| Eval | Train | 14.1247 |
| Train | Eval | 0.7627 |
| Train | Train | 0.6070 |

Encoder dropout produces the main reduction in this crossed experiment. It changes both the encoded latent and the encoder derivatives, so this does not uniquely identify an encoder implementation bug or isolate a single Jacobian. The separately seeded all-train value differs from the ordinary shared-stream all-train mean above by design. These figures must not be conflated.

## Training-only comparison

At t7, averaged equally across the twelve clips per source and six noise/dropout combinations:

| Source | History | Total loss | Style gradient: mean | Style gradient: median clip mean | Total parameter gradient: mean |
| --- | --- | ---: | ---: | ---: | ---: |
| 100STYLE | Present | 0.007020 | 0.007114 | 0.005684 | 0.119061 |
| 100STYLE | Masked | 0.016513 | 0.029586 | 0.018814 | 0.236485 |
| AMASS | Present | 0.009789 | 0.006763 | 0.006803 | 0.155670 |
| AMASS | Masked | 0.057789 | 0.115605 | 0.047794 | 0.537348 |

The mean style-gradient increase is about **4.16× on 100STYLE / 17.1× on AMASS**. Training dropout does not remove the general pattern that style conditioning carries more gradient when history is unavailable. This does not establish that increasing mask probability will improve interpolation: the harder masked task can also increase ambiguity, error and optimization burden.

AMASS remains skewed across clips; its largest training-probe style-gradient norm is **0.7907**, versus the held-out evaluation outlier's15.64. The largest mean AMASS training-clip masked gradient is0.5526. Medians, per-clip rows and separate partition labels are retained so the held-out outlier cannot inflate the training-only summary.

## Decision and next step

Keep the original checkpoint, objective, 15% masking and inference defaults. There is no justified numerical repair or automatic data exclusion here. Do not remove a difficult held-out motion merely to improve metrics, and do not attribute historical training instability to a clip excluded from training.

The next useful experiment is a **bounded 15% versus30% history-masking continuation with matched controls**, preserving the completed paper-adaptation baseline. A concrete proposal is recorded in [HISTORY_MASK_PILOT_V1.md](HISTORY_MASK_PILOT_V1.md). This is a research ablation, not a claim that30% matches the paper.

An implementation prerequisite was found: the production trainer's frozen data protocol checks exact configuration equality, and resume/fork checks the original protocol hash. Merely changing `past_mask_prob` or `epochs` in YAML therefore cannot safely launch this comparison even though `--fork-from` permits some optimizer-setting differences. **Do not weaken those baseline guards or rewrite checkpoint provenance.** A dedicated, step-budgeted ablation path must validate immutable parent data/partition/objective identity separately from its explicit allowed optimization delta, record parent hashes and mark outputs diagnostic-only.

No training jobs were submitted by this audit.

## Validation and artifacts

Eight focused tests passed: controlled mask/dropout pairing and restoration, near-parallel rotation detection, earlier mask/weighted-gradient contracts and adapted-loss behavior. All700 prediction rows and4,200 gradient rows are finite; prediction keys are unique; all300 paired RNG checks pass. Input/partition hashes validate. The two GIFs decode through10 and75 frames, and plots plus representative frames were inspected. All gallery links resolve.

Main reproducible probe:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=. \
.envs/walk-like-that/bin/python -m walk_like_that.evaluation.training_gradient_audit \
  --checkpoint runs/joint_final_20261109/checkpoints/epoch_0100.pt \
  --data data/100style.pkl \
  --style-protocol experiments/reproduction/diffusion_all100_local.json \
  --training-protocol experiments/reproduction/diffusion_all100_carc.json \
  --cache runs/style_only_vs_joint_20261103/cache \
  --amass-protocol runs/style_only_vs_joint_20261103/amass_protocol.json \
  --training-cache runs/training_gradient_audit_20261109_inputs \
  --prior runs/conditioning_audit_20261109 --output runs/new_training_gradient_audit
```

The auxiliary `scripts/diagnostics/outlier_gradient_mechanism.py` uses this run's fixed paths for the crossed-mode/precision illustrations. `scripts/diagnostics/training_gradient_report.py RUN_DIRECTORY` validates and renders the summary after those auxiliary artifacts are present. Selected input paths/hashes and source aliases are in the saved manifest; licensed motion archives stay local/ignored.
