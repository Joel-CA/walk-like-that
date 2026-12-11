# Expanded validation and learning-rate refinement

The completed-job analysis and proposed follow-up experiments are in
[RESULTS.md](RESULTS.md).

The benchmark uses a fixed manifest and the same inputs for every checkpoint:

- 128 disjoint reference/content pairs from all 16 clips of the two styles held
  out from training (Aeroplane and Dinosaur).
- 128 known-style diagnostic pairs (Neutral, Zombie, Chicken, Old).
- All eight diffusion timesteps, three fixed noise seeds, history present/absent,
  and matched/wrong-style references. Denoising uses zero attention bias, matching
  the training objective. The same CPU-generated noise is used across checkpoints.
- 96 ten-second rollouts: four styles, two reference windows each, three noise
  seeds, straight/turning commands, and matching/common Neutral history. These use
  the corrected +2/-1 inference attention biases and velocity correction.

The manifest records the dataset SHA256 and exact windows. Reference/content
windows never overlap within a sample. Known-style targets were seen in training;
they are diagnostics. The two held-out styles now serve as development validation
because they inform checkpoint selection; they are not an untouched final test.

`manifest.json` targets the local pickle; `manifest_carc.json` targets the cluster
pickle. The files contain identical motion arrays and splits (verified for all
810 clips), but stored BVH paths differ by the outer `100STYLE/` directory and
therefore the pickle hashes differ. The cluster manifest maps those paths while
preserving every window, seed, and command. Both scripts enforce the cluster hash.

## Metrics and selection rule

The primary score averages matched-reference MSE over noise seeds and timesteps,
with 85% weight on history-present and 15% on history-absent cases, corresponding
to the original training masking distribution. Clips are averaged within each
style, then styles receive equal weight. Report both history conditions and each
timestep separately. Paired uncertainty is estimated by resampling clips within
each held-out style, not treating correlated windows as independent samples.

Compare the three epoch-24 checkpoints with epoch 18 as a reference. Retain the
continuation checkpoint unless a variant has a lower primary score with a paired
95% bootstrap interval entirely below zero and neither common-history pose-mean
error nor position drift worsens by more than 10%. This is an exploratory decision
rule on only two styles, not proof of broad stylistic superiority.

Rollout position/yaw errors use the original, **unclipped** integrated command
trajectory. Pose-mean/std errors compare heading-local, root-relative link
position distributions with the reference: these are interpretable proxies, not
style classifier accuracy/FID. Ankle sliding is measured below the reference
ankle's 5th-percentile height plus 3 cm. Always inspect contact fraction alongside
sliding; this is a marker-height proxy, not a physical heel-contact measurement.
Bone-length error checks geometric consistency. Raw rollout positions and all
per-window denoising results are retained for further analysis.

## Learning-rate comparison

After reviewing the expanded evaluation, fork the selected epoch-24 checkpoint
into two six-epoch runs, through epoch 30. Both retain identical model weights,
Adam moments, objective, masking probability, data, and initial RNG states. Only
the learning rate differs: 1e-4 vs 3e-5. The lower rate is an ablation, not a stated
paper hyperparameter. A change in GPU architecture can introduce small numerical
differences; use the same GPU type for both training jobs when available.

Each epoch saves weights, logs the existing fixed-reference GIF, and executes the
same expanded validation manifest. `validation/heldout/weighted_mse` is the primary
curve to compare; raw training batches remain stochastic. Evaluation preserves
model mode and Python/NumPy/CPU/CUDA RNG state. Keeping the validation protocol
fixed avoids changing the measurement noise between epochs.

Scripts:

- `scripts/slurm/evaluate_refinement.slurm`: four-checkpoint evaluation array,
  at most two GPUs, one-hour limit per task.
- `scripts/slurm/lr_refinement.slurm`: two training tasks, one GPU each,
  eight-hour limit per task; both request V100 GPUs for hardware consistency.

The training array is submitted with `afterok` dependency on the complete
evaluation array. Each task applies the identical deterministic selection rule,
checks checkpoint/report hashes, and writes its decision and generated config
before training. Incomplete or failed evaluation prevents training from starting.
Only the learning-rate field differs between the two generated configurations.
The training script takes data, checkpoint-directory, output-directory, and
completed-evaluation-directory arguments, in that order.

Submit from an isolated code snapshot with absolute data/checkpoint/output paths.
Use `--account` with the user's cluster allocation. The scripts reuse the existing
W&B login and contain no credentials. Raw benchmark reports are separate from
training runs; each report includes its source checkpoint and manifest hashes.
