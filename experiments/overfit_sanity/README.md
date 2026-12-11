# Known-style source reconstruction and overfit diagnostic

Authorized follow-up to the [completed velocity replication](../velocity_replication/RESULTS.md),
prepared October 21, 2026. The purpose is to separate representation errors,
optimization/objective limitations, sampling/guidance effects and rollout/control
accumulation before a longer retrain or velocity-0.05 sweep.

## Source reconstruction: passed locally

`source_roundtrip.py` independently evaluates BVH rotations with SciPy and
float64 forward kinematics in the original source coordinate system. It compares
those positions with the saved 100STYLE data, the encoded/world round-trip and
rotation-based reconstruction. It uses the existing BVH hierarchy parser, so it
is not a fully independent BVH reader. Native commands are integrated back to
the recorded trajectory as another check.

| Maximum error | Neutral | Zombie |
| --- | ---: | ---: |
| Source vs saved joint positions, m | 6.87e-7 | 8.48e-7 |
| Encode/world round-trip, m | 6.05e-7 | 7.25e-7 |
| Decoded rotation FK, m | 6.45e-7 | 9.83e-7 |
| Native trajectory components | 6.56e-7 | 1.79e-7 |

The maximum rotation-matrix element discrepancy is 3.21e-7. The source/saved
comparison covers the full trimmed/resampled clips; encoded/FK/trajectory checks
cover the selected ten-second segments. Source, encoded and decoded skeletons
agree in the inspected video frame. The separate style reference is also shown;
it is explicitly not a frame-aligned target.

Measured errors and source BVH hashes are in `source_audit.json`. The local video
is `runs/carc/overfit_sanity/source_audit/source_roundtrip.gif`. Before training,
we fixed source position/rotation/trajectory tolerances at 1e-5 (well above the
measured floating-point floor). Jobs require the same source-audited input tensors
by SHA256. Local and cluster pickle files have different path prefixes; both whole
file hashes are recorded, and the selected numerical tensors must match exactly.

## Two matched jobs

| Task | Objective | Budget |
| --- | --- | --- |
| 0 | Existing full reconstruction + geometric losses | 2,000 updates |
| 1 | Reconstruction MSE only | 2,000 updates |

Both start from the exact same epoch-26 weights (step 319,280). For this diagnostic
both use **fresh Adam**, learning rate 1e-4, batch size 32, zero dropout and no
history masking. The full arm retains velocity/consistency/foot weights 0.1 and
the existing height-contact mode. The reconstruction arm computes the other
losses for reporting but only backpropagates reconstruction. Neither changes
production training defaults. These are deliberately easier memorization
conditions and cannot be compared directly to the preceding production loss sweep.

Each job requests one V100, four CPUs, 32 GB and a **one-hour wall limit**, with
at most two concurrent GPUs. The optimizer workload is much smaller than a full
epoch (2,000 vs 12,280 updates); completing in minutes is expected. Evaluation,
rendering, checkpoint uploads and queue time are additional. No successful exit
is inferred from runtime: require 2,000 updates, all evaluation checkpoints and
`result.json`, plus Slurm exit 0:0 and finished W&B state.

## Frozen data and noise

Use one ten-second target segment from each of **Neutral and Zombie**, with a
separate, nonoverlapping 150-frame reference from the same clip. There are 29
contexts per style (58 total), starting every ten frames; their 20-frame futures
cover the entire target segment. Both past and future stay inside this fixed set.
Aeroplane/Dinosaur are excluded. These are training-target diagnostics, not
unseen-motion validation.

Training noise seeds 11/22 define a fixed bank across all 58 windows and eight
noise levels. A saved-seed sampling schedule selects the same window/timestep/noise
triples for both arms. Fresh evaluation noise seeds 101/202/303 are never used
for training. Data, checkpoint, selected tensors, protocol and schedule hashes
are saved; logging and evaluation preserve the training RNG state.

## Evaluation at updates 0, 500, 1,000 and 2,000

Each checkpoint has:

- **2,320 denoising predictions**: all 58 windows × eight timesteps × five noise
  seeds, with training-bank and fresh-noise results kept separate.
- **12 sampled blocks**: both target styles × three fresh seeds × guidance
  settings (0,0) and (+2,-1), using recorded native trajectories/matched history.
- **24 ten-second rollouts**: the same combinations crossed with correction
  disabled/enabled, so guidance and controller effects can be separated.
- Frame-aligned feature MSE, Euclidean joint errors, body-relative joint errors,
  per-joint errors and signed/absolute wrist errors by direction. Root/heading
  errors and rollout errors at seconds 1/3/10 are retained.
- Full metrics/raw arrays, checkpoints after training, a block-comparison GIF
  and a long rollout GIF. Both videos are logged to W&B at every evaluation.

The rollout video shows the exact recorded target, the separate reference
(looped), and all four guidance/correction combinations. A stochastic sampled
motion need not match the phase of one recording: exact-target error is a
memorization/debugging measurement, not a general motion-quality score. Body
relative metrics accompany world errors, rather than aligning away tracking
errors. GIF playback inherits the renderer's timing quantization (ten simulated
seconds plays in about nine); use raw arrays/timestamps for temporal analysis.

## Decision criteria fixed before training

For each style separately, require both training-bank and fresh-noise mean
MSE (equal weighting of noise levels/windows) to fall at least **80%** from update
0, and fresh highest-noise exact joint error to reach **2 cm or less**. These are
practical diagnostic criteria, not paper benchmarks or production promotion gates.
A failure within 2,000 updates does not prove an implementation defect; inspect
the trajectories, per-timestep curves and objective tradeoffs before deciding
whether more bounded optimization or a code correction is appropriate.

If denoising succeeds but unbiased sampled blocks fail, inspect sampling. If
unbiased blocks work and biased blocks fail, inspect guidance. If blocks work
but rollouts degrade, compare correction on/off and the temporal error curves.
A full-versus-reconstruction difference isolates the auxiliary-loss effect under
these controlled conditions. Review both arms and videos before considering the
conditional velocity-0.05 continuation. No automatic production sweep follows.

## Reproduce

```bash
python -m walk_like_that.evaluation.source_roundtrip \
  --data data/100style.pkl --bvh-root data/100STYLE/100STYLE \
  --protocol experiments/overfit_sanity/protocol.json \
  --output runs/carc/overfit_sanity/source_audit

python -m walk_like_that.evaluation.overfit_sanity \
  --data data/100style.pkl \
  --checkpoint runs/carc/overfit_sanity/inputs/epoch_0026.pt \
  --protocol experiments/overfit_sanity/protocol.json \
  --output runs/overfit-full --variant full --device cuda --wandb
```

The cluster entrypoint is `scripts/slurm/overfit_sanity.slurm`. It verifies every file
in an isolated source snapshot, input hashes and the source audit, then runs
attention, benchmark and overfit regression tests (including CUDA). The existing
cluster W&B credentials are used; no credential is placed in the snapshot. Local
submission and job records are under `runs/carc/overfit_sanity/`.
