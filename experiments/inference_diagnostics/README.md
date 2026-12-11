# Inference and reference diagnostics

Completed results and the next training decision are in [RESULTS.md](RESULTS.md).

This batch follows the completed learning-rate comparison in
[../lr_refinement/RESULTS.md](../lr_refinement/RESULTS.md). It evaluates the
low-rate epoch-26 and epoch-28 checkpoints before deciding whether to run the
conditional three-arm fine-tuning experiment.

## Submitted computation

The Slurm array has three tasks, at most two concurrent. Each requests a V100,
four CPU cores, 32 GB RAM, and a two-hour wall limit:

| Task | Computation | Work |
| --- | --- | --- |
| 0 | Attention sweep, epoch 26 | 12 settings, 1,152 ten-second rollouts |
| 1 | Attention sweep, epoch 28 | 12 settings, 1,152 ten-second rollouts |
| 2 | Reference diagnostics, both checkpoints sequentially | 864 ten-second rollouts per checkpoint, plus paired denoising/sampling and embedding analysis |

There are four W&B runs because the third task evaluates two checkpoints. Every
task runs CPU/CUDA attention regression tests and benchmark tests before starting.
Dataset and checkpoint checksums and skeleton/split compatibility are enforced.
Results identify checkpoint hashes, the exact manifest, GPU, and PyTorch version.
Code runs from a new isolated, checksum-verified cluster snapshot; it does not depend
on mutable files in the main remote checkout. Checkpoints are copied into the new
run directory and checked against their recorded hashes.

## Attention sweep

The grid is style bias {0, 1, 2, 4} × history bias {0, -1, -2}. (+2, -1) is the
control for each checkpoint, rerun on the same GPU and code as its alternatives.
All settings reuse the existing eight reference windows, three seeds, two commands,
and matched/common histories. Velocity correction remains enabled. Denoising is
skipped because it uses zero bias and would be identical for every grid setting.

The benchmark's original pose, drift, yaw, bone and contact proxy formulas are
retained. Added measurements include wrist separation, forward wrist position,
and pose-mean errors in one-second windows **ending at 1, 3, and 10 seconds**.
Raw metrics retain each style, reference, seed, command and history so per-style
and temporal changes can be inspected. Every setting saves raw positions and a
reference/generated comparison GIF, also logged to W&B.

A setting qualifies if common-history held-out pose-mean error improves >=15%,
neither held-out style's pose score worsens, drift/yaw/sliding/bone errors each
worsen <=10%, and contact fraction drops by no more than five percentage points.
The bone-length and explicit contact-fraction gates make the earlier visual
distortion/contact checks measurable. The lowest qualifying pose error is the
provisional selection; otherwise retain (+2, -1). `decision.json` is written only
after the complete grid and still requires visual inspection. These are development
proxies on two styles, not style accuracy or a final test-set result.

## Reference diagnostics

Eight target windows × lengths {30,90,150} × reference conditions
{same clip, another clip of the same style, wrong style} give 72 reference cases.
Each is evaluated with three seeds, matched/common history, and native/straight
commands: 864 rollouts per checkpoint.

All same-clip reference windows are disjoint from the **entire** history plus
ten-second target, not only the first predicted block. Short references are nested
within the longer reference window. Cross-clip controls cannot reuse the target
clip. Wrong-style controls remain in the target's seen/held-out split. All exact
content/reference selections are written to `cases.json` before evaluation.

Each case compares:

1. Highest-noise x0 prediction at training-time zero attention bias.
2. Complete eight-step sampling of one future block at (+2, -1).
3. Ten-second autoregression at (+2, -1), including velocity correction.

Native commands are obtained by inverting the recorded root trajectory's discrete
integration, including wrapping yaw. The constant-command control is 0.8 m/s
straight ahead. Within each case, block sampling and rollout share initial and
posterior randomness. Native command variation can trigger the existing F/2 early
rollout update. All stages use matched seeds across reference/history conditions.
Stage comparisons include the documented attention-bias difference; they are not
an isolation of autoregression alone unless comparing sampled block to rollout.

Pose/contact scores for all conditions use a fixed full-length reference from
the **target style**, rather than rewarding a wrong-style sample for matching
the wrong reference. A native-target feature MSE is recorded only for the native
command; a fixed-speed generated motion has no frame-aligned ground truth here.
Raw high-noise, block, and rollout positions are saved. The reference-condition
GIF uses the shared Neutral history and the straight command, with target-style
references shown for comparison. Source reference identities remain in the case
manifest. Videos are logged to W&B for both checkpoints.

An embedding audit uses four evenly selected clips per style and the three
reference lengths, with clip-disjoint nearest neighbors. Results include action
labels and speeds, and stratify neighbors by same/different action. A retrieval
fraction is emitted only for queries with a same-style candidate in that pool;
candidate coverage is reported separately. This avoids interpreting an impossible
same-action retrieval task as an encoder failure. It is an embedding diagnostic,
not a trained classifier evaluation. Style labels are used only for analysis.

## Completion and next decision

`report.json` marks a complete reference evaluation; `progress.json` alone does
not. A sweep requires all 12 reports and `decision.json`. Do not select models
using a truncated grid or an incomplete reference comparison.

After inspecting complete results and videos, use the decision tree in the prior
review: adopt useful inference settings first; if quality remains limited by
training, audit loss gradients/contact masks and run the short control/reduced
velocity/active low-weight contact comparison. If even matched known-style
single-block samples fail, use the small memorization check before scaling up.
The conditional training jobs are not submitted by this diagnostic script.

Example submission from the uploaded snapshot:

```bash
sbatch --account=YOUR_CLUSTER_ACCOUNT scripts/slurm/inference_diagnostics.slurm \
  /absolute/path/data/100style.pkl \
  /absolute/path/inputs \
  /absolute/path/results
```

The script reuses the existing W&B login and contains no credentials. Submission
IDs, snapshot hash, input hashes and result paths are recorded locally under
`runs/carc/inference_diagnostics/jobs.json` after submission.
