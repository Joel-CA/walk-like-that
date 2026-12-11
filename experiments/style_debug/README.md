# Style-conditioning audit and cluster experiments

The October 2026 audit found an inference defect in the installed PyTorch 2.5.1:
its fused `TransformerEncoderLayer` no-grad path treats the finite additive
attention bias as a blocking mask. With +2 for style and -1 for history, both
conditions were blocked. The replacement layer preserves checkpoint parameters
and uses the float-mask-aware attention path. Training already used the regular
path; old checkpoints remain usable without retraining.

With fixed noise/history and the epoch-18 checkpoint, swapping Neutral and
Aeroplane changed the denoiser output by RMS **0.0000 before** and **0.1331 after**
the fix. The no-bias control was 0.0612 in both implementations. This measures
conditioning sensitivity, not style accuracy. The new previews show differences,
but held-out Aeroplane still has weaker arm extension than its reference.

W&B run `jbt31ohj` completed 18 epochs (221,040 updates) before its 12-hour limit.
Its epoch-average total loss decreased from 0.06497 to 0.008514; reconstruction
MSE decreased from 0.02387 to 0.003702. Terminal progress displays last-batch
losses. A small MSE across 348 mixed position/rotation features is not evidence
of either a bug or good autoregressive style fidelity.

## Method audit

The supplied paper's Sec. 4.1 and Appendix A.1 prescribe independent style and
content windows from the same sequence, a normalized register-token embedding,
joint training, 15% history masking, and the transformer/window/diffusion defaults
used here. Those paths are present. Eq. 3 was constructed correctly but the fused
inference kernel misinterpreted its float mask. The loss weights, frame-stride
sampling, exact loss reductions, and procedural embodiment remain reproduction
choices, not a claim of an exact authors' implementation.

The old foot loss was zero for all 18 epochs. Its height test (<1 cm) was applied
to ankle joint centers, which are not ground-level heel markers. The optional
`foot_contact_mode: velocity` uses reference foot displacement <=1 cm/frame,
following the criterion in the pinned CAMDM `PyTorch/network/training.py`.
Our existing loss weight and velocity units (m/s) are retained for the ablation;
this is not an exact copy of CAMDM's loss scaling. `contact_fraction` makes an
inactive contact loss visible. Legacy `height` stays the default to keep the
continuation control comparable.

## Experiments

All three jobs start from the same epoch-18 weights, Adam state, and RNG state.
All use the corrected inference implementation, run through epoch 24 (six
additional full epochs), and retain the same 98/2 training/held-out style split.

| Configuration | Change | Question |
| --- | --- | --- |
| `continuation.yaml` | None | Does more training improve corrected inference? |
| `history_mask_50.yaml` | History masking 0.15 -> 0.50 | Does stronger reliance on the style reference improve control? |
| `velocity_contact.yaml` | Height -> reference-velocity contact | Does activating the foot loss improve contact without harming style? |

The array caps concurrency at two single-GPU jobs, four CPUs and 32 GB RAM each,
with an eight-hour limit per job. Six epochs previously took about four hours;
GPU model and cluster load may change that. This is a single-seed diagnostic,
not a statistically conclusive comparison. Do not automatically select a model
by lowest total training loss: the contact variant changes the objective.

Submit from a code snapshot (using an existing authenticated W&B account):

```bash
sbatch --account=YOUR_CLUSTER_ACCOUNT scripts/slurm/style_debug.slurm \
  /absolute/path/data/100style.pkl \
  /absolute/path/epoch18.pt \
  /absolute/path/experiment-results
```

`WLT_PYTHON` can override the environment Python path. The provided script targets
the user's `<wandb-entity>/walk-like-that` W&B project and contains no credentials.
`--fork-from` preserves optimizer/epoch/step/RNG state but creates a new W&B run;
only optimization and epoch-limit configuration changes are allowed. `--resume`
continues an existing run with the same configuration.

## Inspecting progress

Each completed epoch saves `epoch_NNNN.pt`, atomically replaces `latest.pt`, and
writes `previews/epoch_NNNN.{gif,json,npz}`. W&B receives `preview/styles` and
scalar diagnostics. A time limit can still discard the unfinished epoch; resume
from the latest completed epoch. Epoch checkpoints are approximately 78 MiB each.

The GIF rows are reference motion, generation with matching-style history, and
generation from the same Neutral history. References, command (0.8 m/s), and
noise seed stay fixed across epochs/runs; panels are root-centered for viewing.
The raw reference is not a frame-aligned target for the generated command.
Aeroplane and Dinosaur are labeled held out. Previews preserve training RNG and
model mode. Metrics include matched vs swapped style denoising at low/high
noise, with/without history, and rollout command errors. These few fixed samples
are diagnostics, not a validation set or a substitute for per-style classifier
accuracy/FID on independent clips and multiple noise seeds.

Before extending to 100 epochs, compare epoch-18 and epoch-24 videos, especially
common-history style transitions, and the high-noise swapped-vs-matched MSE gap.
Check contact fraction/foot loss and command errors for the contact experiment.
A formal style classifier needs a separate validation split before its accuracy
can be used for model selection; the original classifier code alone does not
establish that benchmark.

Corrected epoch-18 audit video and metrics:
https://wandb.ai/<wandb-entity>/walk-like-that/runs/0kozor4e
