# Inference transfer review — 2026-10-23

All three tasks in cluster array `13313313` completed with exit code 0:0. Elapsed times were 18:48 (control), 14:46 (velocity 0.03), and 4:34 (the two diagnostic checkpoints). Each task passed 22 startup tests, including CUDA checks.

The review verified 3,911 artifact hashes, 3,072 finite block predictions, 768 finite 300-frame rollouts, all 96 reference-swap comparisons, benchmark aggregates, and 24 GIFs. Source checkpoint identities and paired cases match the declared protocol. Local artifacts: `runs/carc/inference_transfer/review/`; independently recomputed summary: `comparison.json`. Reproduce using `PYTHONPATH=. python experiments/inference_transfer/analyze.py --review runs/carc/inference_transfer/review`.

## Production checkpoint results

Common-history held-out pose error (cm; lower is better):

| Attention settings | Control | Velocity 0.03 |
| --- | ---: | ---: |
| (0,0) | 6.362 | 6.191 |
| (+2,0) | 6.014 | 5.648 |
| (0,-1) | 6.193 | 5.860 |
| (+2,-1), baseline | 6.097 | 5.745 |

**No alternative qualified on either production checkpoint.** The best pose improvements, with (+2,0), were only 1.35% and 1.68%, below the predeclared 15% gate. Position/yaw tracking improved in several alternatives, but this does not establish better style reproduction. The historic joint-centre sliding proxies also worsen for (+2,0): control 0.3374→0.3566 m/s, velocity 0.03 0.3480→0.3699 m/s. These retain their original diagnostic metric definition, separate from the new classifier evaluator's contact protocol.

Frame comparison (`production_frames.png`) still shows attenuation of characteristic poses, including Aeroplane arm posture. Static inspection does not establish temporal quality. Removing attention biases improves native-history blocks most strongly on memorized diagnostic targets; that effect does not transfer into a qualifying production rollout improvement. For example, the full-loss overfit model's exact-reference memorized Neutral/Zombie errors are 0.254/0.242 cm at (0,0), versus 2.050/2.210 cm at (+2,-1); backward-motion errors remain about 5.3 cm.

## Decision

Keep the paper's (+2,-1) baseline. Retain alternatives as ablations. Do not launch the deferred legacy velocity-0.05 continuation or infer that longer legacy training fixes the objective/evaluator discrepancies. Proceed with the versioned objective sanity check and independent classifier validation in [REPRODUCTION.md](../../REPRODUCTION.md).

Recorded W&B runs: [control](https://wandb.ai/<wandb-entity>/walk-like-that/runs/rbvtemi5), [velocity 0.03](https://wandb.ai/<wandb-entity>/walk-like-that/runs/jq0xwevx), [full-loss overfit](https://wandb.ai/<wandb-entity>/walk-like-that/runs/938dp8mw), [reconstruction overfit](https://wandb.ai/<wandb-entity>/walk-like-that/runs/38qvr2tx). Completion above is established by Slurm accounting and downloaded artifacts.
