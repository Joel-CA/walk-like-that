# Paired velocity-loss replication and reference diagnostics

All six tasks completed successfully. See the [final review](RESULTS.md) for
the three paired comparisons, expanded reference diagnostics and next steps.

Authorized follow-up to [the epoch-29 loss comparison](../loss_ablation/RESULTS.md),
prepared 2026-10-20. The velocity-0.03 arm improved denoising and arm shape but
missed the 10% whole-pose improvement gate. These experiments test reproducibility
and the remaining style/control errors; they do not promote that arm or relax
the original gates.

## One six-task array, at most two concurrent GPUs

| Task | Work | Checkpoint | Continuation seed |
| --- | --- | --- | --- |
| 0 | Control, epochs 27–29 | Original epoch 26 | 2027 |
| 1 | Velocity weight 0.03, epochs 27–29 | Original epoch 26 | 2027 |
| 2 | Control, epochs 27–29 | Original epoch 26 | 2028 |
| 3 | Velocity weight 0.03, epochs 27–29 | Original epoch 26 | 2028 |
| 4 | Expanded reference diagnostic | Original control, epoch 29 | Evaluation only |
| 5 | Expanded reference diagnostic | Original velocity 0.03, epoch 29 | Evaluation only |

Each task requests one V100, four CPUs, 32 GB, and a three-hour wall limit. Prior
measurements suggest approximately two hours per training task and roughly
one to one-and-a-half hours per expanded diagnostic: about 10–11 GPU-hours total.
Queue delay is additional. The array limit of two applies to all six tasks together.

All source/input hashes are checked before execution. Inputs are independent
copies in the new run directory; source code is an isolated, hashed snapshot.
Every task runs the attention, benchmark and fork-RNG regression tests, including
their CUDA cases, before training/evaluation. Dataset hashes are enforced by the
evaluation manifest. `inputs.json` records checkpoint sources and SHA256 values.

## Training replication

The two configurations are reused unchanged from `experiments/loss_ablation/`:
`control.yaml` and `velocity_003.yaml`. Each fork preserves the epoch-26 model,
Adam moments and update count, and uses learning rate 3e-5. Three full epochs add
36,840 updates; final epoch/step must be 29/356,120. The 98/2 style split,
history masking, other losses and inference biases (+2, -1) remain fixed.

`--fork-seed` explicitly reseeds Python, NumPy, Torch CPU and CUDA after restoring
weights/Adam and initializing logging. It is allowed only with `--fork-from`.
It is saved in checkpoint/W&B metadata separately from the original configuration
seed. Resuming a run restores its live RNG state and does not repeat the reseed.
The same seed pairs data/reference sampling, diffusion noise and dropout across
control and candidate; different seeds create independent continuation streams.
They are not independent pretraining/model-initialization seeds.

Every epoch saves a checkpoint, short preview, full fixed validation report/raw
rollouts and long comparison video. The primary validation manifest is identical
to the preceding experiment; its 24,576 denoising predictions and 96 ten-second
rollouts must be complete. W&B logs the videos under `evaluation/long_rollouts`.

Review both new pairs at the fixed epoch-29 endpoint and report the original pair
alongside them. Retain the original gates: >=10% held-out pose improvement,
neither style >5% worse, denoising <=5% worse, position/yaw/bone/sliding errors
<=10% worse. Show every pair's pass/fail and effect sizes; do not select the best
seed or earlier epoch. Explicitly inspect Neutral tracking and seen-style heading
regressions. Summarize all three paired effects without claiming three repeats
establish broad unseen-style generalization. No automatic longer training follows.

## Expanded reference diagnostic

`reference_manifest_carc.json` preserves the existing data/windows/seeds and adds
explicit backward-walk (BW) and sideways-walk (SW) same-style reference controls
at 150 frames. Original same-clip, cross-clip and wrong-style cases at 30/90/150
frames remain. The targets remain the original forward-walk windows; this tests
transfer across reference actions, not reconstruction of unseen target actions.

Commands include recorded native trajectories, 0.8 m/s straight travel, and the
existing turning command. Every case pairs matched/common histories and the
three evaluation noise seeds. Each checkpoint therefore evaluates 88 cases,
1,584 full rollouts and 4,752 stage records (high-noise prediction, sampled block,
and ten-second autoregression). Missing requested action clips fail explicitly.

In addition to existing pose/wrist/tracking/contact metrics, records include
upper-body, lower-body and arm mean-pose RMS errors and per-shoulder/elbow/wrist
signed forward/lateral/vertical mean offsets in the character's heading frame.
This separates arm width from directional pose fidelity without claiming
phase-aligned ground truth. Native-command feature MSE remains the only paired
target-feature error. Generated-motion style classification is not inferred from
these proxies. Reference-condition videos include the added action controls.

Compare the same cases between the two checkpoints, stratified by style, action,
reference condition/length, stage, history, command and seed. Focus on whether
the velocity gain persists with cross-action references and whether upper-body
improvement explains the remaining whole-body error. Track Neutral/Aeroplane
heading/control regressions separately. Keep the two development styles labeled
as validation, not an untouched test set.

The existing GIF renderer represents ten simulated seconds in 150 frames but
encodes nine seconds of playback; use simulated timestamps and raw arrays for
temporal measurements. This batch does not change the renderer or metric units.

## Submission record

Submit `scripts/slurm/velocity_replication.slurm` from the verified snapshot with
absolute data, copied-input and result-directory paths. Job IDs, source hashes,
test results and W&B names are recorded in ignored
`runs/carc/velocity_replication/jobs.json`. Online logging uses the existing cluster
W&B credentials; no credentials are stored in the snapshot.
